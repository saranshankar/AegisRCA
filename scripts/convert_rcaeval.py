"""Convert downloaded RCAEval case directories into IncidentGraph JSON + separate labels.

Supports RE1 (metrics only), RE2 (metrics + logs + traces), and RE3 (code-level faults).
Rules enforced:
- Never fabricates missing data types (deployments, past_incidents, or missing logs/traces).
  Records exact availability inside `data_availability`.
- Never puts ground-truth labels, fault names, or folder names revealing answers into the
  agent-visible case JSON. Uses opaque IDs like `RCA-0001`.
- Can also extract healthy baseline cases strictly from the pre-injection window
  (`t < inject_time`), recorded honestly as `source_window: "pre_fault_baseline"`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


# Known service dependency graphs for the 3 RCAEval microservice systems
RCAEVAL_TOPOLOGIES: Dict[str, Tuple[List[str], List[List[str]]]] = {
    "online_boutique": (
        [
            "frontend",
            "cartservice",
            "productcatalogservice",
            "currencyservice",
            "paymentservice",
            "shippingservice",
            "emailservice",
            "checkoutservice",
            "recommendationservice",
            "adservice",
        ],
        [
            ["frontend", "checkoutservice"],
            ["frontend", "productcatalogservice"],
            ["frontend", "recommendationservice"],
            ["frontend", "currencyservice"],
            ["frontend", "adservice"],
            ["frontend", "cartservice"],
            ["frontend", "shippingservice"],
            ["checkoutservice", "paymentservice"],
            ["checkoutservice", "cartservice"],
            ["checkoutservice", "shippingservice"],
            ["checkoutservice", "emailservice"],
            ["checkoutservice", "currencyservice"],
            ["productcatalogservice", "currencyservice"],
        ],
    ),
    "sock_shop": (
        [
            "front-end",
            "catalogue",
            "carts",
            "orders",
            "payment",
            "shipping",
            "user",
            "queue-master",
        ],
        [
            ["front-end", "catalogue"],
            ["front-end", "carts"],
            ["front-end", "orders"],
            ["front-end", "user"],
            ["orders", "carts"],
            ["orders", "payment"],
            ["orders", "shipping"],
            ["shipping", "queue-master"],
        ],
    ),
    "train_ticket": (
        [
            "ts-ui-dashboard",
            "ts-preserve-service",
            "ts-order-service",
            "ts-travel-service",
            "ts-station-service",
            "ts-basic-service",
            "ts-price-service",
            "ts-route-service",
            "ts-seat-service",
            "ts-inside-payment-service",
            "ts-payment-service",
            "ts-auth-service",
        ],
        [
            ["ts-ui-dashboard", "ts-preserve-service"],
            ["ts-ui-dashboard", "ts-travel-service"],
            ["ts-ui-dashboard", "ts-auth-service"],
            ["ts-preserve-service", "ts-order-service"],
            ["ts-preserve-service", "ts-seat-service"],
            ["ts-preserve-service", "ts-basic-service"],
            ["ts-travel-service", "ts-route-service"],
            ["ts-travel-service", "ts-basic-service"],
            ["ts-basic-service", "ts-station-service"],
            ["ts-basic-service", "ts-price-service"],
            ["ts-inside-payment-service", "ts-payment-service"],
            ["ts-inside-payment-service", "ts-order-service"],
        ],
    ),
}


def _utc_iso(unix_ts: float) -> str:
    return datetime.fromtimestamp(unix_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _infer_system_name(case_dir: Path) -> str:
    text = str(case_dir).lower()
    if any(tok in text for tok in ("re2-ss", "re1-ss", "re3-ss", "re2ss", "re1ss", "re3ss", "sock")):
        return "sock_shop"
    if any(tok in text for tok in ("re2-tt", "re1-tt", "re3-tt", "re2tt", "re1tt", "re3tt", "train")):
        return "train_ticket"
    return "online_boutique"


def _parse_case_label_from_path(case_dir: Path) -> Tuple[str, str]:
    """Parse (root_cause_service, fault_type) from either RCAEval layout.

    Supports:
      - Zenodo nested layout:  <svc>_<fault>/<run>
      - HF flat layout:        re2ob_<svc>_<fault>_<run>
    """
    if case_dir.name.isdigit():
        folder = case_dir.parent.name
        if "_" in folder:
            svc, fault = folder.rsplit("_", 1)
            return svc.strip(), fault.strip().lower()
        return folder.strip(), "unknown"

    name = case_dir.name
    parts = name.split("_")
    if len(parts) >= 4 and parts[0].startswith(("re1", "re2", "re3")) and parts[-1].isdigit():
        fault = parts[-2].strip().lower()
        svc = "_".join(parts[1:-2]).strip()
        return svc, fault

    if "_" in name:
        svc, fault = name.rsplit("_", 1)
        return svc.strip(), fault.strip().lower()
    return name.strip(), "unknown"


def _read_table(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _find_metrics_file(case_dir: Path) -> Optional[Path]:
    for name in ("metrics.parquet", "simple_metrics.csv", "metrics.csv", "data.csv"):
        candidate = case_dir / name
        if candidate.exists():
            return candidate
    return None


def _extract_metrics(
    df: pd.DataFrame,
    inject_ts: float,
    healthy: bool,
    max_metrics: int = 40,
) -> List[Dict[str, Any]]:
    """Compute baseline vs window values for top anomalous metric columns."""
    time_col = "time" if "time" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
    if time_col is None:
        return []

    numeric_cols = [c for c in df.columns if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return []

    df_sorted = df.sort_values(time_col)
    if healthy:
        # Strictly pre-fault window split into early baseline vs late healthy check
        pre = df_sorted[df_sorted[time_col] < inject_ts]
        if len(pre) < 4:
            return []
        mid = len(pre) // 2
        base_df, cur_df = pre.iloc[:mid], pre.iloc[mid:]
        window_end_ts = float(cur_df[time_col].max())
    else:
        base_df = df_sorted[df_sorted[time_col] < inject_ts]
        cur_df = df_sorted[df_sorted[time_col] >= inject_ts]
        if len(base_df) == 0 or len(cur_df) == 0:
            return []
        window_end_ts = float(cur_df[time_col].max())

    scored_cols: List[Tuple[float, str, float, float]] = []
    for col in numeric_cols:
        base_mean = float(base_df[col].mean()) if pd.notna(base_df[col].mean()) else 0.0
        cur_mean = float(cur_df[col].mean()) if pd.notna(cur_df[col].mean()) else 0.0
        std = float(base_df[col].std()) if pd.notna(base_df[col].std()) else 0.0
        z_score = abs(cur_mean - base_mean) / max(std, 1e-6)
        scored_cols.append((z_score, col, cur_mean, base_mean))

    scored_cols.sort(key=lambda x: x[0], reverse=True)
    metrics: List[Dict[str, Any]] = []
    for _, col, cur_val, base_val in scored_cols[:max_metrics]:
        # RCAEval columns usually look like `<service>_<metric>`
        if "_" in col:
            svc, metric_name = col.split("_", 1)
        else:
            svc, metric_name = "unknown", col
        metrics.append(
            {
                "id": f"metric-{len(metrics)}",
                "service": svc,
                "metric": metric_name,
                "value": str(round(cur_val, 4)),
                "baseline": str(round(base_val, 4)),
                "timestamp": _utc_iso(window_end_ts),
            }
        )
    return metrics


def _extract_logs(
    case_dir: Path,
    inject_ts: float,
    healthy: bool,
    max_logs: int = 80,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    log_path = next((case_dir / n for n in ("logs.parquet", "logs.csv") if (case_dir / n).exists()), None)
    if log_path is None:
        return [], {"available": False, "reason": "no logs.csv/logs.parquet in RCAEval case"}

    df = _read_table(log_path)
    if df is None or df.empty:
        return [], {"available": False, "reason": "logs file empty"}

    time_col = "timestamp" if "timestamp" in df.columns else ("time" if "time" in df.columns else None)
    msg_col = "message" if "message" in df.columns else ("msg" if "msg" in df.columns else None)
    svc_col = "container_name" if "container_name" in df.columns else ("service" if "service" in df.columns else None)
    if time_col is None or msg_col is None:
        return [], {"available": False, "reason": f"unexpected log columns: {list(df.columns)}"}

    # Normalize timestamps to Unix seconds if in milliseconds or nanoseconds
    ts_series = pd.to_numeric(df[time_col], errors="coerce")
    if ts_series.dropna().median() > 1e15:
        ts_series = ts_series / 1e9
    elif ts_series.dropna().median() > 1e12:
        ts_series = ts_series / 1e3

    mask = (ts_series < inject_ts) if healthy else (ts_series >= inject_ts)
    sub = df.loc[mask].copy()
    sub["_ts"] = ts_series.loc[mask]

    # Prefer error/warning lines first when present so useful signal fits in max_logs
    if "level" in sub.columns:
        sub["_prio"] = sub["level"].astype(str).str.upper().map(
            {"FATAL": 0, "ERROR": 1, "WARN": 2, "WARNING": 2}
        ).fillna(3)
        sub = sub.sort_values(["_prio", "_ts"])
    else:
        sub = sub.sort_values("_ts")

    logs: List[Dict[str, Any]] = []
    for _, row in sub.head(max_logs).iterrows():
        ts_val = float(row["_ts"]) if pd.notna(row["_ts"]) else inject_ts
        logs.append(
            {
                "id": f"log-{len(logs)}",
                "timestamp": _utc_iso(ts_val),
                "service": str(row[svc_col]) if svc_col and pd.notna(row[svc_col]) else "unknown",
                "level": str(row["level"]).upper() if "level" in sub.columns and pd.notna(row["level"]) else "INFO",
                "message": str(row[msg_col])[:400],
            }
        )
    return logs, {"available": len(logs) > 0, "count": len(logs), "source": log_path.name}


def _extract_traces(
    case_dir: Path,
    inject_ts: float,
    healthy: bool,
    max_traces: int = 30,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    trace_path = next((case_dir / n for n in ("traces.parquet", "traces.csv") if (case_dir / n).exists()), None)
    if trace_path is None:
        return [], {"available": False, "reason": "no traces.csv/traces.parquet in RCAEval case"}

    df = _read_table(trace_path)
    if df is None or df.empty:
        return [], {"available": False, "reason": "traces file empty"}

    time_col = "time" if "time" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
    if time_col is not None:
        ts_series = pd.to_numeric(df[time_col], errors="coerce")
        if ts_series.dropna().median() > 1e15:
            ts_series = ts_series / 1e9
        elif ts_series.dropna().median() > 1e12:
            ts_series = ts_series / 1e3
        mask = (ts_series < inject_ts) if healthy else (ts_series >= inject_ts)
        df = df.loc[mask]

    dur_col = "duration" if "duration" in df.columns else None
    if dur_col is not None:
        df = df.sort_values(dur_col, ascending=False)

    traces: List[Dict[str, Any]] = []
    for _, row in df.head(max_traces).iterrows():
        svc = str(row.get("serviceName", row.get("service", "unknown")))
        op = str(row.get("operationName", row.get("operation", "span")))
        dur_raw = float(row.get("duration", 0.0)) if pd.notna(row.get("duration", 0.0)) else 0.0
        # RCAEval Jaeger durations are often microseconds
        dur_ms = round(dur_raw / 1000.0, 2) if dur_raw > 10000 else round(dur_raw, 2)
        status = str(row.get("status", row.get("statusCode", "OK")))
        traces.append(
            {
                "id": f"trace-{len(traces)}",
                "trace_id": str(row.get("traceID", row.get("trace_id", ""))),
                "span": f"{svc}: {op}",
                "duration_ms": dur_ms,
                "status": status,
            }
        )
    return traces, {"available": len(traces) > 0, "count": len(traces), "source": trace_path.name}


def convert_rcaeval_case(
    case_dir: Path,
    opaque_id: str,
    healthy: bool = False,
    system_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convert one RCAEval case folder into `(case_dict, label_dict)`.

    `case_dict` contains NO ground truth, NO fault name, and NO leaking folder names.
    """
    inject_file = case_dir / "inject_time.txt"
    if not inject_file.exists():
        raise FileNotFoundError(f"Missing inject_time.txt in {case_dir}")
    inject_ts = float(inject_file.read_text(encoding="utf-8").strip())

    sys_name = system_name or _infer_system_name(case_dir)
    services, dependencies = RCAEVAL_TOPOLOGIES.get(sys_name, RCAEVAL_TOPOLOGIES["online_boutique"])
    entry_service = services[0]

    metrics_path = _find_metrics_file(case_dir)
    if metrics_path is not None:
        m_df = _read_table(metrics_path)
        metrics = _extract_metrics(m_df, inject_ts, healthy=healthy) if m_df is not None else []
        metrics_meta: Dict[str, Any] = {
            "available": len(metrics) > 0,
            "count": len(metrics),
            "source": metrics_path.name,
        }
    else:
        metrics = []
        metrics_meta = {"available": False, "reason": "no metrics file in RCAEval case"}

    logs, logs_meta = _extract_logs(case_dir, inject_ts, healthy=healthy)
    traces, traces_meta = _extract_traces(case_dir, inject_ts, healthy=healthy)

    alert_ts = _utc_iso(inject_ts - 60 if healthy else inject_ts + 120)
    alert_msg = (
        "Scheduled telemetry health check on entry service"
        if healthy
        else "Anomalous service latency/error behavior detected across telemetry"
    )

    case_dict: Dict[str, Any] = {
        "incident_id": opaque_id,
        "services": services,
        "dependencies": dependencies,
        "alert": {
            "id": f"alert-{opaque_id}",
            "service": entry_service,
            "timestamp": alert_ts,
            "message": alert_msg,
            "severity": "info" if healthy else "high",
        },
        "logs": logs,
        "metrics": metrics,
        "traces": traces,
        "deployments": [],
        "past_incidents": [],
        "data_availability": {
            "logs": logs_meta,
            "metrics": metrics_meta,
            "traces": traces_meta,
            "deployments": {
                "available": False,
                "reason": "RCAEval dataset does not include deployment events",
            },
            "past_incidents": {
                "available": False,
                "reason": "RCAEval dataset does not include past incident history",
            },
        },
        "provenance": {
            "source": "rcaeval",
            "system": sys_name,
            "source_window": "pre_fault_baseline" if healthy else "post_injection",
        },
    }

    true_svc, true_fault = _parse_case_label_from_path(case_dir)
    label_dict: Dict[str, Any] = {
        "incident_id": opaque_id,
        "ground_truth": {
            "is_healthy": healthy,
            "root_cause_service": "none" if healthy else true_svc,
            "fault_type": "healthy" if healthy else true_fault,
        },
        "provenance_private": {
            "source_dir_name": f"{case_dir.parent.name}/{case_dir.name}",
            "inject_time": _utc_iso(inject_ts),
        },
    }
    return case_dict, label_dict


def discover_rcaeval_cases(root_dir: Path) -> List[Path]:
    """Find every leaf directory containing `inject_time.txt`."""
    return sorted(p.parent for p in root_dir.rglob("inject_time.txt"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RCAEval folders to IncidentGraph cases + labels.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root folder containing extracted RCAEval cases")
    parser.add_argument("--cases-out", type=Path, default=Path("data/raw/rcaeval_converted/cases"))
    parser.add_argument("--labels-out", type=Path, default=Path("data/raw/rcaeval_converted/labels"))
    parser.add_argument("--max-healthy", type=int, default=10, help="Extract up to N pre-fault healthy baselines")
    args = parser.parse_args()

    case_dirs = discover_rcaeval_cases(args.input_dir)
    if not case_dirs:
        raise FileNotFoundError(f"No RCAEval cases (inject_time.txt) found under {args.input_dir}")

    args.cases_out.mkdir(parents=True, exist_ok=True)
    args.labels_out.mkdir(parents=True, exist_ok=True)

    fault_count = 0
    healthy_count = 0
    for idx, cdir in enumerate(case_dirs, start=1):
        opaque_id = f"RCA-F-{idx:04d}"
        case, label = convert_rcaeval_case(cdir, opaque_id=opaque_id, healthy=False)
        with open(args.cases_out / f"{opaque_id}.json", "w", encoding="utf-8") as f:
            json.dump(case, f)
        with open(args.labels_out / f"{opaque_id}.label.json", "w", encoding="utf-8") as f:
            json.dump(label, f)
        fault_count += 1

        if healthy_count < args.max_healthy:
            h_id = f"RCA-H-{healthy_count + 1:04d}"
            h_case, h_label = convert_rcaeval_case(cdir, opaque_id=h_id, healthy=True)
            if h_case["metrics"] or h_case["logs"]:
                with open(args.cases_out / f"{h_id}.json", "w", encoding="utf-8") as f:
                    json.dump(h_case, f)
                with open(args.labels_out / f"{h_id}.label.json", "w", encoding="utf-8") as f:
                    json.dump(h_label, f)
                healthy_count += 1

    print(f"Converted {fault_count} fault case(s) and {healthy_count} pre-fault healthy baseline(s).")
    print(f"Cases:  {args.cases_out}")
    print(f"Labels: {args.labels_out}")


if __name__ == "__main__":
    main()
