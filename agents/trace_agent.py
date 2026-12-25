from typing import Any, Dict
from agents.state import RCAState


def trace_agent_node(state: RCAState) -> Dict[str, Any]:
    """2c. Parallel agent: inspects distributed trace spans for failing/slow hops."""
    incident = state["incident"]
    findings = []

    for t in incident.get("traces", []):
        findings.append(
            f"[trace:{t.get('trace_id', '')}] {t.get('span')} "
            f"duration={t.get('duration_ms')}ms status={t.get('status')}"
        )

    return {"trace_findings": findings or ["No trace spans found."]}