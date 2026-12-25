from typing import Any, Dict
from rag.evidence import format_trace_evidence
from agents.state import RCAState


def trace_agent_node(state: RCAState) -> Dict[str, Any]:
    """2c. Parallel agent: inspects distributed trace spans for failing/slow hops."""
    incident = state["incident"]
    items = format_trace_evidence(incident)
    findings = [item["text"] for item in items]
    return {
        "trace_items": items,
        "trace_findings": findings or ["No trace spans found."],
    }
