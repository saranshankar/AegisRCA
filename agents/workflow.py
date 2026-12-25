import time
from typing import Any, Dict, Optional
from langgraph.graph import END, START, StateGraph
from config import settings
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
from agents.verifier_agent import route_after_verification, verifier_node
from agents.human_gate import human_gate_node


def build_rca_workflow(
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
):
    """Compile the full multi-agent LangGraph workflow."""
    graph = StateGraph(RCAState)

    # Nodes
    graph.add_node("triage", triage_node)
    graph.add_node("log_agent", make_log_agent_node(vector_store=vector_store))
    graph.add_node("metric_agent", metric_agent_node)
    graph.add_node("trace_agent", trace_agent_node)
    graph.add_node("deploy_agent", deploy_agent_node)
    graph.add_node("hypothesis", make_hypothesis_node(llm=llm))
    graph.add_node("verifier", verifier_node)
    graph.add_node("human_gate", human_gate_node)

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


def run_multi_agent(
    incident: Dict[str, Any],
    human_approved: bool | None = False,
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
) -> Dict[str, Any]:
    """System 4 (Full): LangGraph multi-agent RCA system with strict evidence-ID verifier."""
    clean_inc = strip_ground_truth(incident)
    app = build_rca_workflow(llm=llm, vector_store=vector_store)
    initial_state: RCAState = {
        "incident": clean_inc,
        "retry_count": 0,
        "max_retries": settings.MAX_VERIFY_RETRIES,
        "human_approved": human_approved,
        "total_tokens": 0,
    }

    start = time.perf_counter()
    final_state = app.invoke(initial_state)
    latency = round(time.perf_counter() - start, 3)

    hypothesis = final_state.get("hypothesis", {}) or {}
    claims = hypothesis.get("claims", []) or []
    return {
        "status": final_state.get("status", hypothesis.get("status", "insufficient_evidence")),
        "root_cause_service": hypothesis.get("root_cause_service", "unknown"),
        "top_3_services": hypothesis.get("top_3_services", []),
        "explanation": hypothesis.get("explanation", ""),
        "claims": claims,
        "evidence_ids": extract_cited_ids(hypothesis),
        "verified": final_state.get("verified", False),
        "retries_used": min(final_state.get("retry_count", 0), initial_state["max_retries"]),
        "verification_feedback": final_state.get("verification_feedback", ""),
        "execution_status": final_state.get("execution_status", ""),
        "latency_sec": latency,
        "approx_tokens": final_state.get("total_tokens", 0),
        "system": "multi_agent",
    }
