"""Collect one normalized IncidentGraph case from a running OpenTelemetry Demo.

Queries Prometheus (metrics), Jaeger (traces), an exported JSONL log file, and an
optional deployments JSON file. Missing sources are recorded honestly under
`data_availability` — nothing is ever fabricated.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import requests

from scripts.prepare_data import OTEL_DEMO_DEPENDENCIES, OTEL_DEMO_SERVICES


def _utc_iso(unix_ts: float) -> str:
    return datetime.fromtimestamp(unix_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_logs_from_jsonl(
    logs_path: Optional[Path],
    start_ts: float,
    end_ts: float,
    max_logs: int = 200,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read logs in [start_ts, end_ts] from a JSONL file (expects `t`, `service`, `level`, `msg`)."""
    if logs_path is None or not logs_path.exists():
        return [], {"available": False, "reason": "logs JSONL file not provided or not found"}

    logs: List[Dict[str, Any]] = []
    with open(logs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = row.get("t")
            if ts is None:
                continue
            try:
                ts_val = float(ts)
            except (TypeError, ValueError):
                continue
            if start_ts <= ts_val <= end_ts:
                logs.append(
                    {
                        "id": f"log-{len(logs)}",
                        "timestamp": _utc_iso(ts_val),
                        "service": str(row.get("service", "unknown")),
                        "level": str(row.get("level", "INFO")).upper(),
                        "message": str(row.get("msg", row.get("message", ""))),
                    }
                )
            if len(logs) >= max_logs:
                break

    return logs, {"available": len(logs) > 0, "count": len(logs), "source": str(logs_path)}


def collect_prometheus_metrics(
    prometheus_url: Optional[str],
    start_ts: float,
    end_ts: float,
    queries: Optional[Dict[str, str]] = None,
    timeout_s: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query Prometheus instant/range metrics for the incident window."""
    if not prometheus_url:
        return [], {"available": False, "reason": "prometheus_url not configured"}

    default_queries = {
        "error_rate": 'sum(rate(traces_spanmetrics_calls_total{status_code="STATUS_CODE_ERROR"}[1m])) by (service_name)',
        "p99_latency_ms": 'histogram_quantile(0.99, sum(rate(traces_spanmetrics_latency_bucket[1m])) by (le, service_name))',
    }
    active_queries = queries or default_queries
    metrics: List[Dict[str, Any]] = []
    errors: List[str] = []

    for metric_name, promql in active_queries.items():
        try:
            resp = requests.get(
                f"{prometheus_url.rstrip('/')}/api/v1/query_range",
                params={
                    "query": promql,
                    "start": start_ts,
                    "end": end_ts,
                    "step": "30s",
                },
                timeout=timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
            for series in payload.get("data", {}).get("result", []):
                svc = series.get("metric", {}).get("service_name", "unknown")
                values = series.get("values", [])
                if not values:
                    continue
                last_ts, last_val = values[-1]
                first_val = values[0][1]
                metrics.append(
                    {
                        "id": f"metric-{len(metrics)}",
                        "service": str(svc),
                        "metric": metric_name,
                        "value": str(round(float(last_val), 4)),
                        "baseline": str(round(float(first_val), 4)),
                        "timestamp": _utc_iso(float(last_ts)),
                    }
                )
        except Exception as exc:
            errors.append(f"{metric_name}: {exc}")

    if not metrics and errors:
        return [], {"available": False, "reason": "; ".join(errors)}
    meta: Dict[str, Any] = {"available": len(metrics) > 0, "count": len(metrics), "source": prometheus_url}
    if errors:
        meta["warnings"] = errors
    return metrics, meta


def collect_jaeger_traces(
    jaeger_url: Optional[str],
    service: str,
    start_ts: float,
    end_ts: float,
    limit: int = 20,
    timeout_s: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query Jaeger HTTP API for trace spans in [start_ts, end_ts]."""
    if not jaeger_url:
        return [], {"available": False, "reason": "jaeger_url not configured"}

    try:
        resp = requests.get(
            f"{jaeger_url.rstrip('/')}/api/traces",
            params={
                "service": service,
                "start": int(start_ts * 1_000_000),
                "end": int(end_ts * 1_000_000),
                "limit": limit,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        return [], {"available": False, "reason": str(exc)}

    traces: List[Dict[str, Any]] = []
    for trace in payload.get("data", []):
        trace_id = trace.get("traceID", "")
        processes = trace.get("processes", {})
        for span in trace.get("spans", [])[:5]:
            proc = processes.get(span.get("processID", ""), {})
            svc_name = proc.get("serviceName", service)
            op = span.get("operationName", "unknown")
            dur_ms = round(float(span.get("duration", 0)) / 1000.0, 2)
            tags = {t.get("key"): t.get("value") for t in span.get("tags", [])}
            is_err = bool(tags.get("error")) or tags.get("otel.status_code") == "ERROR"
            traces.append(
                {
                    "id": f"trace-{len(traces)}",
                    "trace_id": trace_id,
                    "span": f"{svc_name}: {op}",
                    "duration_ms": dur_ms,
                    "status": "ERROR" if is_err else "OK",
                }
            )
    return traces, {"available": len(traces) > 0, "count": len(traces), "source": jaeger_url}


def collect_deployments(
    deployments_path: Optional[Path],
    start_ts: float,
    end_ts: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load deployment events from a JSON file if provided."""
    if deployments_path is None or not deployments_path.exists():
        return [], {"available": False, "reason": "deployments JSON file not provided or not found"}

    with open(deployments_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    deployments: List[Dict[str, Any]] = []
    for row in rows:
        ts_str = row.get("timestamp", "")
        try:
            ts_val = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
        if start_ts - 900 <= ts_val <= end_ts:
            deployments.append(row)

    return deployments, {
        "available": len(deployments) > 0,
        "count": len(deployments),
        "source": str(deployments_path),
    }


def collect_otel_case(
    incident_id: str,
    alert_service: str,
    alert_message: str,
    start_ts: float,
    end_ts: float,
    logs_path: Optional[Path] = None,
    prometheus_url: Optional[str] = None,
    jaeger_url: Optional[str] = None,
    deployments_path: Optional[Path] = None,
    alert_severity: str = "high",
    otel_demo_version: str = "unknown",
) -> Dict[str, Any]:
    """Assemble one label-free IncidentGraph case with explicit provenance & availability."""
    logs, logs_meta = collect_logs_from_jsonl(logs_path, start_ts, end_ts)
    metrics, metrics_meta = collect_prometheus_metrics(prometheus_url, start_ts, end_ts)
    traces, traces_meta = collect_jaeger_traces(jaeger_url, alert_service, start_ts, end_ts)
    deployments, deps_meta = collect_deployments(deployments_path, start_ts, end_ts)

    return {
        "incident_id": incident_id,
        "services": OTEL_DEMO_SERVICES,
        "dependencies": OTEL_DEMO_DEPENDENCIES,
        "alert": {
            "id": f"alert-{incident_id}",
            "service": alert_service,
            "timestamp": _utc_iso(end_ts),
            "message": alert_message,
            "severity": alert_severity,
        },
        "logs": logs,
        "metrics": metrics,
        "traces": traces,
        "deployments": deployments,
        "past_incidents": [],
        "data_availability": {
            "logs": logs_meta,
            "metrics": metrics_meta,
            "traces": traces_meta,
            "deployments": deps_meta,
            "past_incidents": {
                "available": False,
                "reason": "no historical incident archive configured for this export",
            },
        },
        "provenance": {
            "source": "opentelemetry_demo",
            "otel_demo_version": otel_demo_version,
            "window_start": _utc_iso(start_ts),
            "window_end": _utc_iso(end_ts),
            "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect one incident case from OpenTelemetry Demo.")
    parser.add_argument("--incident-id", required=True)
    parser.add_argument("--alert-service", default="frontend")
    parser.add_argument("--alert-message", default="Elevated error rate or latency detected")
    parser.add_argument("--start-ts", type=float, required=True, help="Unix start timestamp (seconds)")
    parser.add_argument("--end-ts", type=float, required=True, help="Unix end timestamp (seconds)")
    parser.add_argument("--logs", type=Path, default=None)
    parser.add_argument("--prometheus-url", default=None)
    parser.add_argument("--jaeger-url", default=None)
    parser.add_argument("--deployments", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--otel-version", default="unknown")
    args = parser.parse_args()

    case = collect_otel_case(
        incident_id=args.incident_id,
        alert_service=args.alert_service,
        alert_message=args.alert_message,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
        logs_path=args.logs,
        prometheus_url=args.prometheus_url,
        jaeger_url=args.jaeger_url,
        deployments_path=args.deployments,
        otel_demo_version=args.otel_version,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    print(f"Saved case {args.incident_id} to {args.out}")
    print("Data availability:", json.dumps(case["data_availability"], indent=2))


if __name__ == "__main__":
    main()
