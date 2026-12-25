"""Ablation runners required by PRD Section 11:
- `run_without_verifier`: multi-agent workflow with verifier bypassed
- `run_without_graph`: multi-agent workflow with KG scoping/dependencies removed
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from agents.hypothesis_agent import make_hypothesis_node
from agents.log_agent import make_log_agent_node
from agents.metric_agent import metric_agent_node
from agents.state import RCAState
from agents.trace_agent import trace_agent_node
from langgraph.graph import END, START, StateGraph
from rag.baseline_llm import extract_cited_ids
from rag.evidence import format_deploy_evidence, format_past_incident_evidence, strip_ground_truth
from rag.vector_store import VectorStore


def _no_graph_triage(state: RCAState) -> Dict[str, Any]:
    inc = strip_ground_truth(state["incident"])
    alert = inc["alert"]
    # No graph traversal: scope is ONLY the raw services list (no 2-hop KG context)
    return {
        "incident": inc,
        "alert_service": alert["service"],
        "alert_timestamp": alert["timestamp"],
        "alert_message": alert["message"],
        "scope_services": list(inc.get("services", [])),
        "retry_count": 0,
        "max_retries": state.get("max_retries", 2),
        "total_tokens": 0,
    }


def _no_graph_deploy_node(state: RCAState) -> Dict[str, Any]:
    inc = state["incident"]
    alert_ts = state["alert_timestamp"]
    items = (
        format_deploy_evidence(inc.get("deployments", []))
        + format_past_incident_evidence(inc.get("past_incidents", []), alert_timestamp=alert_ts)
    )
    return {
        "deploy_items": items,
        "deploy_findings": [x["text"] for x in items] or ["None"],
    }


def _pass_through_verifier(state: RCAState) -> Dict[str, Any]:
    """Bypass verification completely to measure what the verifier actually contributes."""
    hyp = state.get("hypothesis", {}) or {}
    return {
        "verified": True,
        "status": hyp.get("status", "diagnosed"),
        "hypothesis": hyp,
        "verification_feedback": "ABLATION: verifier bypassed.",
    }


def run_without_verifier(
    incident: Dict[str, Any],
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
) -> Dict[str, Any]:
    """Ablation 1: Multi-agent GraphRAG WITHOUT the verifier loop."""
    from agents.triage_agent import triage_node
    from agents.deploy_agent import deploy_agent_node
    from agents.human_gate import human_gate_node

    clean_inc = strip_ground_truth(incident)
    g = StateGraph(RCAState)
    g.add_node("triage", triage_node)
    g.add_node("log_agent", make_log_agent_node(vector_store=vector_store))
    g.add_node("metric_agent", metric_agent_node)
    g.add_node("trace_agent", trace_agent_node)
    g.add_node("deploy_agent", deploy_agent_node)
    g.add_node("hypothesis", make_hypothesis_node(llm=llm))
    g.add_node("verifier", _pass_through_verifier)
    g.add_node("human_gate", human_gate_node)

    g.add_edge(START, "triage")
    for n in ("log_agent", "metric_agent", "trace_agent", "deploy_agent"):
        g.add_edge("triage", n)
        g.add_edge(n, "hypothesis")
    g.add_edge("hypothesis", "verifier")
    g.add_edge("verifier", "human_gate")
    g.add_edge("human_gate", END)

    app = g.compile()
    t0 = time.perf_counter()
    final_state = app.invoke({"incident": clean_inc, "retry_count": 0, "max_retries": 0, "total_tokens": 0})
    lat = round(time.perf_counter() - t0, 3)

    hyp = final_state.get("hypothesis", {}) or {}
    return {
        "system": "ablation_no_verifier",
        "status": final_state.get("status", "diagnosed"),
        "root_cause_service": hyp.get("root_cause_service", "unknown"),
        "top_3_services": hyp.get("top_3_services", []),
        "claims": hyp.get("claims", []) or [],
        "evidence_ids": extract_cited_ids(hyp),
        "verified": True,
        "latency_sec": lat,
        "approx_tokens": int(final_state.get("total_tokens", 0)),
        "cost_usd": 0.0,
    }


def run_without_graph(
    incident: Dict[str, Any],
    llm: Optional[Any] = None,
    vector_store: Optional[VectorStore] = None,
) -> Dict[str, Any]:
    """Ablation 2: Multi-agent workflow WITH verifier but WITHOUT KG traversal."""
    from agents.verifier_agent import route_after_verification, verifier_node
    from agents.human_gate import human_gate_node

    clean_inc = strip_ground_truth(incident)
    g = StateGraph(RCAState)
    g.add_node("triage", _no_graph_triage)
    g.add_node("log_agent", make_log_agent_node(vector_store=vector_store))
    g.add_node("metric_agent", metric_agent_node)
    g.add_node("trace_agent", trace_agent_node)
    g.add_node("deploy_agent", _no_graph_deploy_node)
    g.add_node("hypothesis", make_hypothesis_node(llm=llm))
    g.add_node("verifier", verifier_node)
    g.add_node("human_gate", human_gate_node)

    g.add_edge(START, "triage")
    for n in ("log_agent", "metric_agent", "trace_agent", "deploy_agent"):
        g.add_edge("triage", n)
        g.add_edge(n, "hypothesis")
    g.add_edge("hypothesis", "verifier")
    g.add_conditional_edges(
        "verifier",
        route_after_verification,
        {"hypothesis": "hypothesis", "human_gate": "human_gate"},
    )
    g.add_edge("human_gate", END)

    app = g.compile()
    t0 = time.perf_counter()
    final_state = app.invoke({"incident": clean_inc, "retry_count": 0, "max_retries": 2, "total_tokens": 0})
    lat = round(time.perf_counter() - t0, 3)

    hyp = final_state.get("hypothesis", {}) or {}
    return {
        "system": "ablation_no_graph",
        "status": final_state.get("status", "insufficient_evidence"),
        "root_cause_service": hyp.get("root_cause_service", "unknown"),
        "top_3_services": hyp.get("top_3_services", []),
        "claims": hyp.get("claims", []) or [],
        "evidence_ids": extract_cited_ids(hyp),
        "verified": bool(final_state.get("verified", False)),
        "latency_sec": lat,
        "approx_tokens": int(final_state.get("total_tokens", 0)),
        "cost_usd": 0.0,
    }
