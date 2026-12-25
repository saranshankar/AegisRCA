from typing import Any, Dict
from agents.state import RCAState


def human_gate_node(state: RCAState) -> Dict[str, Any]:
    """5. Human-in-the-loop approval gate before any remediation action executes."""
    # In automated benchmark runs, `human_approved` can be pre-set to False (dry-run)
    approved = state.get("human_approved", None)
    action = state.get("proposed_action", "No remediation proposed.")

    if approved is True:
        status = f"APPROVED: Ready to execute -> {action}"
    elif approved is False:
        status = f"BLOCKED (dry-run / rejected by human): {action}"
    else:
        status = f"AWAITING_HUMAN_APPROVAL: {action}"

    return {
        "human_approved": approved,
        "execution_status": status,
    }