from datetime import datetime
from typing import Any, Dict, List, Optional


def strip_ground_truth(incident: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of the incident dict without any ground_truth label."""
    return {k: v for k, v in incident.items() if k != "ground_truth"}


def _parse_iso_ts(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _normalize_id(raw_id: str, prefix: str) -> str:
    """Turn KG node IDs like 'deploy:dep-101' or 'incident:past-01' into clean IDs."""
    text = str(raw_id).strip()
    if ":" in text:
        text = text.split(":", 1)[1]
    if not text:
        return prefix
    return text


def format_log_evidence(incident: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, log in enumerate(incident.get("logs", [])):
        ev_id = str(log.get("id") or f"log-{idx}")
        text = (
            f"[{ev_id}] [{log.get('timestamp', '')}] "
            f"[{log.get('service', 'unknown')}] "
            f"{log.get('level', 'INFO')}: {log.get('message', '')}"
        )
        items.append(
            {
                "id": ev_id,
                "text": text,
                "service": log.get("service", "unknown"),
                "timestamp": log.get("timestamp", ""),
                "level": log.get("level", "INFO"),
            }
        )
    return items


def format_metric_evidence(
    incident: Dict[str, Any],
    scope: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    scope_set = set(scope) if scope else None
    items: List[Dict[str, Any]] = []
    for idx, m in enumerate(incident.get("metrics", [])):
        if scope_set and m.get("service") not in scope_set:
            continue
        ev_id = str(m.get("id") or f"metric-{idx}")
        text = (
            f"[{ev_id}] [{m.get('timestamp', '')}] {m.get('service')} "
            f"{m.get('metric')}={m.get('value')} (baseline={m.get('baseline')})"
        )
        items.append(
            {
                "id": ev_id,
                "text": text,
                "service": m.get("service", "unknown"),
                "timestamp": m.get("timestamp", ""),
            }
        )
    return items


def format_trace_evidence(incident: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, t in enumerate(incident.get("traces", [])):
        ev_id = str(t.get("id") or f"trace-{idx}")
        text = (
            f"[{ev_id}] [trace:{t.get('trace_id', '')}] {t.get('span')} "
            f"duration={t.get('duration_ms')}ms status={t.get('status')}"
        )
        items.append(
            {
                "id": ev_id,
                "text": text,
            }
        )
    return items


def format_deploy_evidence(deploys: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, d in enumerate(deploys):
        raw_id = d.get("id") or f"dep-{idx}"
        ev_id = _normalize_id(str(raw_id), f"dep-{idx}")
        text = (
            f"[{ev_id}] [DEPLOY {d.get('timestamp', '')}] "
            f"{d.get('service', 'unknown')}@{d.get('version', 'unknown')}: "
            f"{d.get('change_summary', '')}"
        )
        items.append(
            {
                "id": ev_id,
                "text": text,
                "service": d.get("service", "unknown"),
                "timestamp": d.get("timestamp", ""),
            }
        )
    return items


def format_past_incident_evidence(
    past_incidents: List[Dict[str, Any]],
    alert_timestamp: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Format past incidents with stable IDs, strictly older than alert_timestamp if given."""
    alert_dt = _parse_iso_ts(alert_timestamp)
    items: List[Dict[str, Any]] = []
    for idx, p in enumerate(past_incidents):
        if alert_dt is not None:
            p_dt = _parse_iso_ts(p.get("timestamp"))
            if p_dt is None or p_dt >= alert_dt:
                continue
        raw_id = p.get("id") or f"past-{idx}"
        ev_id = _normalize_id(str(raw_id), f"past-{idx}")
        text = (
            f"[{ev_id}] [PAST INCIDENT {p.get('timestamp', '')}] "
            f"{p.get('service', 'unknown')}: {p.get('root_cause', '')} "
            f"(fix: {p.get('resolution', '')})"
        )
        items.append(
            {
                "id": ev_id,
                "text": text,
                "service": p.get("service", "unknown"),
                "timestamp": p.get("timestamp", ""),
            }
        )
    return items


def collect_valid_evidence_map(incident: Dict[str, Any]) -> Dict[str, str]:
    """Build the authoritative map of evidence_id -> text for an incident.

    Only past incidents strictly older than the alert timestamp are considered valid.
    """
    alert_ts = incident.get("alert", {}).get("timestamp")
    all_items = (
        format_log_evidence(incident)
        + format_metric_evidence(incident)
        + format_trace_evidence(incident)
        + format_deploy_evidence(incident.get("deployments", []))
        + format_past_incident_evidence(incident.get("past_incidents", []), alert_timestamp=alert_ts)
    )
    return {item["id"]: item["text"] for item in all_items}
