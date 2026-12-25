from typing import Any, Dict
from agents.state import RCAState


def metric_agent_node(state: RCAState) -> Dict[str, Any]:
    """2b. Parallel agent: inspects CPU, memory, latency, and error-rate anomalies."""
    incident = state["incident"]
    scope = set(state.get("scope_services", []))
    findings = []

    for m in incident.get("metrics", []):
        if not scope or m.get("service") in scope:
            findings.append(
                f"[{m.get('timestamp', '')}] {m.get('service')} "
                f"{m.get('metric')}={m.get('value')} (baseline={m.get('baseline')})"
            )

    return {"metric_findings": findings or ["No metric anomalies in scope."]}