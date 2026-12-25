from typing import Any, Dict
from agents.state import RCAState


def verifier_node(state: RCAState) -> Dict[str, Any]:
    """4. Rejects any hypothesis without grounded evidence and triggers retry up to limit."""
    hypothesis = state.get("hypothesis", {})
    root_cause = str(hypothesis.get("root_cause_service", "")).strip()
    evidence = hypothesis.get("evidence", [])
    retry_count = state.get("retry_count", 0)

    # Pool all actual evidence gathered by the 4 parallel agents
    all_findings = (
        state.get("log_findings", [])
        + state.get("metric_findings", [])
        + state.get("trace_findings", [])
        + state.get("deploy_findings", [])
    )
    findings_blob = "\n".join(all_findings).lower()

    issues = []
    if not root_cause or root_cause.lower() == "unknown":
        issues.append("root_cause_service is missing or 'unknown'.")

    if not evidence or not isinstance(evidence, list):
        issues.append("No evidence items were cited. You must cite exact lines from the agent findings.")
    else:
        grounded = [e for e in evidence if str(e).strip() and str(e).strip()[:30].lower() in findings_blob]
        if not grounded:
            issues.append(
                "None of the cited evidence matched actual findings. Copy exact snippets verbatim from the findings."
            )

    if issues:
        return {
            "verified": False,
            "verification_feedback": " ".join(issues),
            "retry_count": retry_count + 1,
        }

    return {
        "verified": True,
        "verification_feedback": "Verified: claim is grounded in collected evidence.",
    }


def route_after_verification(state: RCAState) -> str:
    """Conditional edge: retry hypothesis if rejected and under retry limit."""
    if state.get("verified", False):
        return "human_gate"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "hypothesis"
    return "human_gate"