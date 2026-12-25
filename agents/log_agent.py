from typing import Any, Dict
from config import settings
from rag.vector_store import VectorStore
from agents.state import RCAState


def log_agent_node(state: RCAState) -> Dict[str, Any]:
    """2a. Parallel agent: retrieves relevant error logs from ChromaDB."""
    incident = state["incident"]
    vs = VectorStore(reset=False)
    vs.index_incident_logs(incident)

    query = f"{state['alert_service']} {state['alert_message']}"
    results = vs.search(
        query=query,
        top_k=settings.RAG_TOP_K,
        where={"incident_id": incident["incident_id"]},
    )

    findings = [item["text"] for item in results]
    return {"log_findings": findings}