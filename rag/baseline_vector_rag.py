import time
from typing import Any, Dict
from config import settings
from rag.baseline_llm import _estimate_tokens, get_llm, parse_json_response
from rag.vector_store import VectorStore


def run_vector_rag(
    incident: Dict[str, Any],
    vector_store: VectorStore | None = None,
) -> Dict[str, Any]:
    """System 2: Vector RAG baseline (semantic search over logs & runbooks)."""
    llm = get_llm()
    vs = vector_store or VectorStore(reset=True)
    vs.index_incident_logs(incident)

    alert = incident["alert"]
    services = incident.get("services", [])
    query = f"{alert['service']} {alert['message']}"

    retrieved = vs.search(
        query=query,
        top_k=settings.RAG_TOP_K,
        where={"incident_id": incident["incident_id"]},
    )
    evidence_block = "\n".join(f"- {item['text']}" for item in retrieved) or "None found."

    prompt = f"""You are an SRE investigating a production outage.
Use the alert and the retrieved logs below to identify the root-cause service.

Alert Service: {alert['service']}
Alert Time: {alert['timestamp']}
Alert Message: {alert['message']}
Services: {', '.join(services)}

Retrieved Logs (Vector Search):
{evidence_block}

Respond with ONLY valid JSON in this exact format:
{{
  "root_cause_service": "<single service name>",
  "top_3_services": ["<svc1>", "<svc2>", "<svc3>"],
  "explanation": "<short reasoning grounded in the retrieved logs>",
  "evidence": ["<exact log snippet cited>"]
}}"""

    start = time.perf_counter()
    response = llm.invoke(prompt)
    latency = round(time.perf_counter() - start, 3)

    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = parse_json_response(content)
    parsed["latency_sec"] = latency
    parsed["approx_tokens"] = _estimate_tokens(prompt) + _estimate_tokens(content)
    parsed["system"] = "vector_rag"
    return parsed