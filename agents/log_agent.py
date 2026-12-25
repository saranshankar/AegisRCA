from typing import Any, Dict, Optional
from config import settings
from rag.vector_store import VectorStore
from agents.state import RCAState


def make_log_agent_node(vector_store: Optional[VectorStore] = None):
    def log_agent_node(state: RCAState) -> Dict[str, Any]:
        """2a. Parallel agent: retrieves relevant error logs with evidence IDs from ChromaDB."""
        incident = state["incident"]
        vs = vector_store or VectorStore(reset=False)
        vs.index_incident_logs(incident)

        query = f"{state['alert_service']} {state['alert_message']}"
        results = vs.search(
            query=query,
            top_k=settings.RAG_TOP_K,
            where={"incident_id": incident["incident_id"]},
        )

        items = [{"id": r["id"], "text": r["text"]} for r in results if r.get("id")]
        findings = [item["text"] for item in items]
        return {"log_items": items, "log_findings": findings}

    return log_agent_node


log_agent_node = make_log_agent_node()
