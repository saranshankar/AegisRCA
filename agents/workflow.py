import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from langgraph.graph import END, START, StateGraph
from config import settings
from core.limits import BudgetExceededError, RunBudget
from core.prompts import get_prompt_hashes
from core.schemas import build_prd_report
from core.tracing import StepTracer, estimate_cost_usd
from rag.baseline_llm import extract_cited_ids
from rag.evidence import strip_ground_truth
from rag.vector_store import VectorStore
from agents.state import RCAState
from agents.triage_agent import triage_node
from agents.log_agent import make_log_agent_node
from agents.metric_agent import metric_agent_node
from agents.trace_agent import trace_agent_node
from agents.deploy_agent import deploy_agent_node
from agents.hypothesis_agent import make_hypothesis_node
from agents.verifier_agent import make_verifier_node, route_after_verification, verifier_node
from agents.human_gate import human_gate_node


def build_rca_workflow(
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
    budget: Optional[RunBudget] = None,
    tracer: Optional[StepTracer] = None,
    semantic_verifier: Optional[Any] = None,
):
    """Compile the full multi-agent LangGraph workflow."""
    graph = StateGraph(RCAState)

    def _traced(name: str, fn):
        def _wrapped(state: RCAState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            if budget is not None:
                budget.check_time()
            out = fn(state)
            if tracer is not None:
                tracer.log_step(
                    step_name=name,
                    step_input={"alert_service": state.get("alert_service"), "retry_count": state.get("retry_count", 0)},
                    step_output={k: v for k, v in out.items() if k != "incident"},
                    duration_s=time.perf_counter() - t0,
                )
            return out

        return _wrapped

    # Nodes
    graph.add_node("triage", _traced("triage", triage_node))
    graph.add_node("log_agent", make_log_agent_node(vector_store=vector_store, budget=budget, tracer=tracer))
    graph.add_node("metric_agent", _traced("metric_agent", metric_agent_node))
    graph.add_node("trace_agent", _traced("trace_agent", trace_agent_node))
    graph.add_node("deploy_agent", _traced("deploy_agent", deploy_agent_node))
    graph.add_node("hypothesis", make_hypothesis_node(llm=llm, budget=budget, tracer=tracer))
    graph.add_node("verifier", _traced("verifier", make_verifier_node(semantic_verifier=semantic_verifier)))
    graph.add_node("human_gate", _traced("human_gate", human_gate_node))

    # 1. Start -> Triage
    graph.add_edge(START, "triage")

    # 2. Triage -> 4 parallel investigators
    graph.add_edge("triage", "log_agent")
    graph.add_edge("triage", "metric_agent")
    graph.add_edge("triage", "trace_agent")
    graph.add_edge("triage", "deploy_agent")

    # 3. Fan-in all 4 parallel investigators -> Hypothesis
    graph.add_edge("log_agent", "hypothesis")
    graph.add_edge("metric_agent", "hypothesis")
    graph.add_edge("trace_agent", "hypothesis")
    graph.add_edge("deploy_agent", "hypothesis")

    # 4. Hypothesis -> Verifier -> (retry up to max_retries or Human Gate)
    graph.add_edge("hypothesis", "verifier")
    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {
            "hypothesis": "hypothesis",
            "human_gate": "human_gate",
        },
    )

    # 5. Human Gate -> End
    graph.add_edge("human_gate", END)

    return graph.compile()


def _hypothesis_to_causes(hypothesis: Dict[str, Any], status: str) -> List[Dict[str, Any]]:
    if status != "diagnosed":
        return []
    raw_causes = hypothesis.get("causes")
    if isinstance(raw_causes, list) and raw_causes:
        return raw_causes
    claims = hypothesis.get("claims", []) or []
    return [
        {
            "rank": 1,
            "service": hypothesis.get("root_cause_service", "unknown"),
            "fault_type": hypothesis.get("fault_type", "unknown"),
            "confidence": float(hypothesis.get("confidence", 0.5)),
            "claims": claims,
        }
    ]


def run_multi_agent(
    incident: Dict[str, Any],
    human_approved: bool | None = False,
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
    budget: Optional[RunBudget] = None,
    traces_dir: Optional[Path] = None,
    save_trace: bool = True,
    semantic_verifier: Optional[Any] = None,
) -> Dict[str, Any]:
    """System 4 (Full): LangGraph multi-agent RCA system with limits, tracing, and PRD JSON output."""
    clean_inc = strip_ground_truth(incident)
    inc_id = clean_inc["incident_id"]
    active_budget = budget or RunBudget()
    tracer = (
        StepTracer(
            incident_id=inc_id,
            system="multi_agent",
            prompt_hashes=get_prompt_hashes(),
            traces_dir=traces_dir,
        )
        if save_trace
        else None
    )

    app = build_rca_workflow(
        llm=llm,
        vector_store=vector_store,
        budget=active_budget,
        tracer=tracer,
        semantic_verifier=semantic_verifier,
    )
    initial_state: RCAState = {
        "incident": clean_inc,
        "retry_count": 0,
        "max_retries": active_budget.max_retries,
        "human_approved": human_approved,
        "total_tokens": 0,
    }

    start = time.perf_counter()
    try:
        final_state = app.invoke(initial_state)
        status = final_state.get("status", "insufficient_evidence")
        hypothesis = final_state.get("hypothesis", {}) or {}
        if hypothesis.get("status") == "healthy":
            status = "healthy"
        verified = bool(final_state.get("verified", False))
        retries_used = min(final_state.get("retry_count", 0), active_budget.max_retries)
        feedback = final_state.get("verification_feedback", "")
        exec_status = final_state.get("execution_status", "")
        total_tokens = int(final_state.get("total_tokens", active_budget.tokens_used))
    except BudgetExceededError as exc:
        status = "insufficient_evidence"
        hypothesis = {
            "root_cause_service": "unknown",
            "top_3_services": [],
            "explanation": f"Stopped safely due to execution limit: {exc}",
            "claims": [],
            "suggested_action": "Manual investigation required (run budget exceeded).",
        }
        verified = False
        retries_used = min(active_budget.retries_used, active_budget.max_retries)
        feedback = str(exc)
        exec_status = f"STOPPED_BY_LIMIT ({exc.kind}): {exc}"
        total_tokens = active_budget.tokens_used
        if tracer is not None:
            tracer.log_step(
                step_name="budget_stop",
                step_input=active_budget.snapshot(),
                step_output={"reason": str(exc)},
                duration_s=time.perf_counter() - start,
                status="stopped",
                error=str(exc),
            )

    duration_s = round(time.perf_counter() - start, 3)
    cost_usd = estimate_cost_usd(total_tokens)
    suggested_action = hypothesis.get(
        "suggested_action",
        hypothesis.get("proposed_action", "Manual investigation required."),
    )
    prd_report = build_prd_report(
        incident_id=inc_id,
        status=status if status in ("diagnosed", "insufficient_evidence", "healthy") else "insufficient_evidence",
        causes=_hypothesis_to_causes(hypothesis, status),
        suggested_action=suggested_action,
        cost_usd=cost_usd,
        duration_s=duration_s,
    ).to_prd_dict()

    if tracer is not None:
        tracer.finalize(prd_report, budget_snapshot=active_budget.snapshot())

    claims = hypothesis.get("claims", []) or []
    return {
        **prd_report,
        "prd_report": prd_report,
        "root_cause_service": hypothesis.get("root_cause_service", "unknown"),
        "top_3_services": hypothesis.get("top_3_services", []),
        "explanation": hypothesis.get("explanation", ""),
        "claims": claims,
        "evidence_ids": extract_cited_ids(hypothesis),
        "verified": verified,
        "retries_used": retries_used,
        "verification_feedback": feedback,
        "execution_status": exec_status,
        "latency_sec": duration_s,
        "approx_tokens": total_tokens,
        "trace_path": str(tracer.trace_path) if tracer is not None else None,
        "run_id": tracer.run_id if tracer is not None else None,
        "model_name": settings.MODEL_NAME,
        "temperature": settings.LLM_TEMPERATURE,
        "system": "multi_agent",
    }
