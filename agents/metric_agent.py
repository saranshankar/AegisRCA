from typing import Any, Dict
from rag.evidence import format_metric_evidence
from agents.state import RCAState


def metric_agent_node(state: RCAState) -> Dict[str, Any]:
    """2b. Parallel agent: inspects CPU, memory, latency, and error-rate anomalies."""
    incident = state["incident"]
    scope = state.get("scope_services") or None
    items = format_metric_evidence(incident, scope=scope)
    findings = [item["text"] for item in items]
    return {
        "metric_items": items,
        "metric_findings": findings or ["No metric anomalies in scope."],
    }
