import time
from typing import Any, Dict, Optional
from config import settings
from core.limits import RunBudget, retry_tool
from core.tracing import StepTracer
from rag.evidence import format_log_evidence
from rag.hybrid_search import hybrid_search
from rag.vector_store import VectorStore
from agents.state import RCAState


def make_log_agent_node(
    vector_store: Optional[VectorStore] = None,
    budget: Optional[RunBudget] = None,
    tracer: Optional[StepTracer] = None,
):
    def log_agent_node(state: RCAState) -> Dict[str, Any]:
        """2a. Parallel agent: hybrid BM25 + vector search over incident logs."""
        t0 = time.perf_counter()
        incident = state["incident"]
        log_docs = format_log_evidence(incident)
        vs = vector_store or VectorStore(reset=False)

        def _index_and_search():
            vs.index_incident_logs(incident)
            query = f"{state['alert_service']} {state['alert_message']}"
            return hybrid_search(
                query=query,
                documents=log_docs,
                vector_store=vs,
                top_k=settings.RAG_TOP_K,
                where={"incident_id": incident["incident_id"]},
            )

        results = retry_tool(_index_and_search, budget=budget)
        items = [{"id": r["id"], "text": r["text"]} for r in results if r.get("id")]
        findings = [item["text"] for item in items]

        if tracer is not None:
            tracer.log_step(
                step_name="log_agent",
                step_input={"query": f"{state['alert_service']} {state['alert_message']}"},
                step_output={"matched_ids": [i["id"] for i in items]},
                duration_s=time.perf_counter() - t0,
            )
        return {"log_items": items, "log_findings": findings}

    return log_agent_node


log_agent_node = make_log_agent_node()
