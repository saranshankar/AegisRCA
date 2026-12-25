import time
from typing import Any, Dict, Optional
from core.limits import RunBudget, retry_tool
from core.prompts import CLOSE_TAG, HYPOTHESIS_PROMPT_TEMPLATE, OPEN_TAG, wrap_untrusted_block
from core.tracing import StepTracer, estimate_cost_usd
from rag.baseline_llm import _estimate_tokens, get_llm, parse_json_response
from agents.state import RCAState


def make_hypothesis_node(
    llm: Optional[Any] = None,
    budget: Optional[RunBudget] = None,
    tracer: Optional[StepTracer] = None,
):
    def hypothesis_node(state: RCAState) -> Dict[str, Any]:
        """3. Synthesizes findings inside untrusted-data delimiters into PRD-shaped claims."""
        t0 = time.perf_counter()
        active_llm = llm or get_llm()

        logs = "\n".join(f"- {x}" for x in state.get("log_findings", [])) or "None"
        metrics = "\n".join(f"- {x}" for x in state.get("metric_findings", [])) or "None"
        traces = "\n".join(f"- {x}" for x in state.get("trace_findings", [])) or "None"
        deploys = "\n".join(f"- {x}" for x in state.get("deploy_findings", [])) or "None"

        raw_evidence_text = (
            f"Log Agent Findings:\n{logs}\n\n"
            f"Metric Agent Findings:\n{metrics}\n\n"
            f"Trace Agent Findings:\n{traces}\n\n"
            f"Deployment & Past Incident Agent Findings:\n{deploys}"
        )
        untrusted_section = wrap_untrusted_block(raw_evidence_text)

        feedback = state.get("verification_feedback", "")
        feedback_block = (
            f"\nPREVIOUS VERIFICATION REJECTION (FIX THIS):\n{feedback}\n"
            if feedback
            else ""
        )

        prompt = HYPOTHESIS_PROMPT_TEMPLATE.format(
            open_tag=OPEN_TAG,
            close_tag=CLOSE_TAG,
            alert_service=state["alert_service"],
            alert_timestamp=state["alert_timestamp"],
            alert_message=state["alert_message"],
            scope_services=", ".join(state.get("scope_services", [])),
            untrusted_section=untrusted_section,
            feedback_block=feedback_block,
        )

        response = retry_tool(lambda: active_llm.invoke(prompt), budget=budget)
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = parse_json_response(content)
        parsed.setdefault("claims", [])
        if not parsed.get("suggested_action") and parsed.get("proposed_action"):
            parsed["suggested_action"] = parsed["proposed_action"]

        step_tokens = _estimate_tokens(prompt) + _estimate_tokens(content)
        if budget is not None:
            budget.record_tokens(step_tokens)

        total_tokens = state.get("total_tokens", 0) + step_tokens
        if tracer is not None:
            tracer.log_step(
                step_name="hypothesis",
                step_input={"retry_count": state.get("retry_count", 0), "prompt_chars": len(prompt)},
                step_output=parsed,
                duration_s=time.perf_counter() - t0,
                tokens=step_tokens,
                cost_usd=estimate_cost_usd(step_tokens),
            )
        return {
            "hypothesis": parsed,
            "proposed_action": parsed.get("suggested_action", parsed.get("proposed_action", "Manual investigation required")),
            "total_tokens": total_tokens,
        }

    return hypothesis_node


hypothesis_node = make_hypothesis_node()
