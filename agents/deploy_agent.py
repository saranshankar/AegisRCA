from typing import Any, Dict
from config import settings
from graph.build_kg import build_kg_from_incident
from graph.query_kg import get_recent_deployments, get_related_past_incidents
from agents.state import RCAState


def deploy_agent_node(state: RCAState) -> Dict[str, Any]:
    """2d. Parallel agent: checks recent deployments & past incidents via Temporal KG."""
    incident = state["incident"]
    kg = build_kg_from_incident(incident)
    scope = state.get("scope_services", [state["alert_service"]])

    deploys = get_recent_deployments(
        kg=kg,
        services=scope,
        alert_timestamp=state["alert_timestamp"],
        window_minutes=settings.TEMP_WINDOW_MINUTES,
    )
    past = get_related_past_incidents(kg=kg, services=scope)

    findings = [
        f"[DEPLOY {d['timestamp']}] {d['service']}@{d['version']} ({d['id']}): {d['change_summary']}"
        for d in deploys
    ]
    for p in past:
        findings.append(
            f"[PAST INCIDENT {p['timestamp']}] {p['service']}: {p['root_cause']} (fix: {p['resolution']})"
        )

    return {"deploy_findings": findings or ["No deployments or past incidents in window."]}