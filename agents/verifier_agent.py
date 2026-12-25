from typing import Any, Dict, Set
from agents.state import RCAState


def _collect_valid_ids(state: RCAState) -> Set[str]:
    """Build the set of real evidence IDs gathered by the parallel agents."""
    valid: Set[str] = set()
    for key in ("log_items", "metric_items", "trace_items", "deploy_items"):
        for item in state.get(key, []) or []:
            if isinstance(item, dict) and item.get("id"):
                valid.add(str(item["id"]).strip())
    return valid


def verifier_node(state: RCAState) -> Dict[str, Any]:
    """4. Strictly verifies that every claim cites >=1 real evidence ID and no fake IDs."""
    hypothesis = state.get("hypothesis", {}) or {}
    hyp_status = str(hypothesis.get("status", "diagnosed")).strip().lower()
    root_cause = str(hypothesis.get("root_cause_service", "")).strip()
    claims = hypothesis.get("claims", [])
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    valid_ids = _collect_valid_ids(state)
    issues = []

    if hyp_status == "healthy":
        if not isinstance(claims, list) or len(claims) == 0:
            issues.append("Healthy verdict still requires at least one claim citing observed evidence IDs.")
    elif not root_cause or root_cause.lower() == "unknown":
        issues.append("root_cause_service is missing or 'unknown'.")

    if not isinstance(claims, list) or len(claims) == 0:
        issues.append("No structured claims were provided. Provide claims with valid evidence_ids.")
    else:
        for idx, claim in enumerate(claims):
            if not isinstance(claim, dict):
                issues.append(f"Claim {idx} is not an object with text and evidence_ids.")
                continue
            text = str(claim.get("text", "")).strip()
            ev_ids = claim.get("evidence_ids")
            if not text:
                issues.append(f"Claim {idx} has empty text.")
            if not isinstance(ev_ids, list) or len(ev_ids) == 0:
                issues.append(f"Claim {idx} has no evidence_ids.")
                continue

            cleaned_ids = [str(eid).strip() for eid in ev_ids if str(eid).strip()]
            if not cleaned_ids:
                issues.append(f"Claim {idx} has only blank evidence_ids.")
                continue

            missing = [eid for eid in cleaned_ids if eid not in valid_ids]
            if missing:
                issues.append(
                    f"Claim {idx} cites unknown/invalid evidence_ids: {missing}. "
                    f"Allowed IDs: {sorted(valid_ids)}"
                )

    if issues:
        next_retry = retry_count + 1
        exhausted = next_retry > max_retries
        result: Dict[str, Any] = {
            "verified": False,
            "verification_feedback": " ".join(issues),
            "retry_count": next_retry,
            "status": "insufficient_evidence" if exhausted else "retrying",
        }
        if exhausted:
            # Do not report an unverified diagnosis as final
            result["hypothesis"] = {
                "root_cause_service": "unknown",
                "top_3_services": [],
                "explanation": "Insufficient verified evidence after maximum retries.",
                "claims": [],
                "status": "insufficient_evidence",
                "rejection_reasons": issues,
            }
            result["proposed_action"] = "Manual investigation required (insufficient evidence)."
        return result

    final_status = "healthy" if hyp_status == "healthy" else "diagnosed"
    verified_hypothesis = {**hypothesis, "status": final_status}
    return {
        "verified": True,
        "status": final_status,
        "hypothesis": verified_hypothesis,
        "verification_feedback": "Verified: all claims cite valid collected evidence IDs.",
    }


def route_after_verification(state: RCAState) -> str:
    """Conditional edge: retry hypothesis up to max_retries times, else stop."""
    if state.get("verified", False):
        return "human_gate"
    if state.get("status") == "insufficient_evidence":
        return "human_gate"
    if state.get("retry_count", 0) <= state.get("max_retries", 2):
        return "hypothesis"
    return "human_gate"
