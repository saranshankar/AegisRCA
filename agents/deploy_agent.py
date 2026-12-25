from typing import Any, Dict
from config import settings
from graph.build_kg import build_kg_from_incident
from graph.query_kg import get_recent_deployments, get_related_past_incidents
from rag.evidence import format_deploy_evidence, format_past_incident_evidence
from agents.state import RCAState


def deploy_agent_node(state: RCAState) -> Dict[str, Any]:
    """2d. Parallel agent: checks recent deployments & strictly older past incidents via KG."""
    incident = state["incident"]
    kg = build_kg_from_incident(incident)
    scope = state.get("scope_services", [state["alert_service"]])
    alert_ts = state["alert_timestamp"]

    deploys = get_recent_deployments(
        kg=kg,
        services=scope,
        alert_timestamp=alert_ts,
        window_minutes=settings.TEMP_WINDOW_MINUTES,
    )
    past = get_related_past_incidents(
        kg=kg,
        services=scope,
        alert_timestamp=alert_ts,
    )

    deploy_items = format_deploy_evidence(deploys)
    past_items = format_past_incident_evidence(past, alert_timestamp=alert_ts)
    items = deploy_items + past_items
    findings = [item["text"] for item in items]

    return {
        "deploy_items": items,
        "deploy_findings": findings or ["No deployments or past incidents in window."],
    }
