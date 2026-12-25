from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from config import settings
from graph.build_kg import TemporalKnowledgeGraph
from graph.schema import EdgeType, NodeType


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _edge_is_valid_at(data: Dict[str, Any], as_of_dt: Optional[datetime]) -> bool:
    if as_of_dt is None:
        return True
    vf = data.get("valid_from")
    vt = data.get("valid_to")
    if vf:
        try:
            if _parse_ts(vf) > as_of_dt:
                return False
        except ValueError:
            pass
    if vt:
        try:
            if _parse_ts(vt) < as_of_dt:
                return False
        except ValueError:
            pass
    return True


def get_downstream_services(
    kg: TemporalKnowledgeGraph,
    service: str,
    max_hops: int = settings.KG_MAX_HOPS,
    as_of: Optional[str] = None,
) -> List[str]:
    """Return services called by `service` (up to `max_hops`, default 2), respecting valid_from/valid_to."""
    start = f"svc:{service}"
    if start not in kg.graph:
        return []

    as_of_dt = _parse_ts(as_of) if as_of else None
    visited = {start}
    frontier = [(start, 0)]
    results: List[str] = []

    while frontier:
        node, depth = frontier.pop(0)
        if depth >= max_hops:
            continue
        for _, neighbor, data in kg.graph.out_edges(node, data=True):
            if (
                data.get("edge_type") == EdgeType.CALLS.value
                and neighbor not in visited
                and _edge_is_valid_at(data, as_of_dt)
            ):
                visited.add(neighbor)
                results.append(kg.graph.nodes[neighbor]["name"])
                frontier.append((neighbor, depth + 1))

    return results


def get_upstream_services(
    kg: TemporalKnowledgeGraph,
    service: str,
    max_hops: int = settings.KG_MAX_HOPS,
    as_of: Optional[str] = None,
) -> List[str]:
    """Return services that call `service` (up to `max_hops`, default 2), respecting valid_from/valid_to."""
    start = f"svc:{service}"
    if start not in kg.graph:
        return []

    as_of_dt = _parse_ts(as_of) if as_of else None
    visited = {start}
    frontier = [(start, 0)]
    results: List[str] = []

    while frontier:
        node, depth = frontier.pop(0)
        if depth >= max_hops:
            continue
        for caller, _, data in kg.graph.in_edges(node, data=True):
            if (
                data.get("edge_type") == EdgeType.CALLS.value
                and caller not in visited
                and _edge_is_valid_at(data, as_of_dt)
            ):
                visited.add(caller)
                results.append(kg.graph.nodes[caller]["name"])
                frontier.append((caller, depth + 1))

    return results


def get_recent_deployments(
    kg: TemporalKnowledgeGraph,
    services: List[str],
    alert_timestamp: str,
    window_minutes: int = 15,
) -> List[Dict[str, Any]]:
    """Find deployments to any of `services` within `window_minutes` before the alert."""
    alert_dt = _parse_ts(alert_timestamp)
    cutoff_dt = alert_dt - timedelta(minutes=window_minutes)
    target_set = set(services)
    deploys: List[Dict[str, Any]] = []

    for node_id, data in kg.graph.nodes(data=True):
        if data.get("node_type") != NodeType.DEPLOYMENT.value:
            continue
        if data.get("service") not in target_set:
            continue
        ts = data.get("timestamp")
        if not ts:
            continue
        dep_dt = _parse_ts(ts)
        if cutoff_dt <= dep_dt <= alert_dt:
            deploys.append(
                {
                    "id": node_id,
                    "service": data["service"],
                    "version": data.get("version"),
                    "timestamp": ts,
                    "change_summary": data.get("change_summary", ""),
                }
            )

    deploys.sort(key=lambda x: x["timestamp"], reverse=True)
    return deploys


def get_related_past_incidents(
    kg: TemporalKnowledgeGraph,
    services: List[str],
    alert_timestamp: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve past incidents affecting `services` strictly older than `alert_timestamp`."""
    alert_dt = _parse_ts(alert_timestamp) if alert_timestamp else None
    target_set = set(services)
    incidents: List[Dict[str, Any]] = []

    for node_id, data in kg.graph.nodes(data=True):
        if data.get("node_type") != NodeType.INCIDENT.value:
            continue
        if data.get("service") not in target_set:
            continue
        ts = data.get("timestamp")
        if alert_dt is not None:
            if not ts:
                continue
            try:
                inc_dt = _parse_ts(ts)
            except ValueError:
                continue
            if inc_dt >= alert_dt:
                continue
        incidents.append(
            {
                "id": node_id,
                "service": data["service"],
                "timestamp": ts,
                "root_cause": data.get("root_cause", ""),
                "resolution": data.get("resolution", ""),
            }
        )

    incidents.sort(key=lambda x: x.get("timestamp") or "", reverse=True)
    return incidents


def build_graph_context(
    kg: TemporalKnowledgeGraph,
    alert_service: str,
    alert_timestamp: str,
    window_minutes: int = 15,
    max_hops: int = settings.KG_MAX_HOPS,
) -> Dict[str, Any]:
    """Assemble full neighborhood + temporal context for a given alert."""
    downstream = get_downstream_services(kg, alert_service, max_hops=max_hops, as_of=alert_timestamp)
    upstream = get_upstream_services(kg, alert_service, max_hops=max_hops, as_of=alert_timestamp)
    scope = [alert_service] + downstream

    return {
        "alert_service": alert_service,
        "alert_timestamp": alert_timestamp,
        "upstream_services": upstream,
        "downstream_services": downstream,
        "recent_deployments": get_recent_deployments(kg, scope, alert_timestamp, window_minutes),
        "past_incidents": get_related_past_incidents(kg, scope, alert_timestamp=alert_timestamp),
    }
