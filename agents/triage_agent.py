from typing import Any, Dict
from config import settings
from graph.build_kg import build_kg_from_incident
from graph.query_kg import build_graph_context
from rag.evidence import strip_ground_truth
from agents.state import RCAState


def triage_node(state: RCAState) -> Dict[str, Any]:
    """1. Reads the alert and scopes affected downstream services via the 2-hop Temporal KG."""
    incident = strip_ground_truth(state["incident"])
    alert = incident["alert"]

    kg = build_kg_from_incident(incident)
    graph_ctx = build_graph_context(
        kg=kg,
        alert_service=alert["service"],
        alert_timestamp=alert["timestamp"],
        window_minutes=settings.TEMP_WINDOW_MINUTES,
        max_hops=settings.KG_MAX_HOPS,
    )

    scope_services = [alert["service"]] + graph_ctx["downstream_services"]

    return {
        "incident": incident,
        "alert_service": alert["service"],
        "alert_timestamp": alert["timestamp"],
        "alert_message": alert["message"],
        "scope_services": scope_services,
        "retry_count": state.get("retry_count", 0),
        "max_retries": state.get("max_retries", settings.MAX_VERIFY_RETRIES),
        "total_tokens": state.get("total_tokens", 0),
    }
