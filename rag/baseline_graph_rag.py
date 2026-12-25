import time
from typing import Any, Dict
from config import settings
from graph.build_kg import build_kg_from_incident
from graph.query_kg import build_graph_context
from rag.baseline_llm import _estimate_tokens, get_llm, parse_json_response
from rag.vector_store import VectorStore


def run_graph_rag(
    incident: Dict[str, Any],
    vector_store: VectorStore | None = None,
) -> Dict[str, Any]:
    """System 3: GraphRAG baseline (vector search + temporal knowledge graph traversal)."""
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

    kg = build_kg_from_incident(incident)
    graph_ctx = build_graph_context(
        kg=kg,
        alert_service=alert["service"],
        alert_timestamp=alert["timestamp"],
        window_minutes=settings.TEMP_WINDOW_MINUTES,
    )

    deploys_block = "\n".join(
        f"- [{d['timestamp']}] {d['service']}@{d['version']} ({d['id']}): {d['change_summary']}"
        for d in graph_ctx["recent_deployments"]
    ) or "None in time window."

    past_block = "\n".join(
        f"- [{p['timestamp']}] {p['service']}: {p['root_cause']} (fix: {p['resolution']})"
        for p in graph_ctx["past_incidents"]
    ) or "None found."

    prompt = f"""You are an SRE investigating a production outage.
Use the alert, retrieved logs, AND temporal knowledge graph context below to identify the root-cause service.

Alert Service: {alert['service']}
Alert Time: {alert['timestamp']}
Alert Message: {alert['message']}
Services: {', '.join(services)}

Dependency Traversal (GraphRAG):
- Upstream callers: {', '.join(graph_ctx['upstream_services']) or 'None'}
- Downstream dependencies: {', '.join(graph_ctx['downstream_services']) or 'None'}

Recent Deployments (within {settings.TEMP_WINDOW_MINUTES} min before alert):
{deploys_block}

Related Past Incidents:
{past_block}

Retrieved Logs (Vector Search):
{evidence_block}

Respond with ONLY valid JSON in this exact format:
{{
  "root_cause_service": "<single service name>",
  "top_3_services": ["<svc1>", "<svc2>", "<svc3>"],
  "explanation": "<short reasoning grounded in logs, dependencies, and deployment timestamps>",
  "evidence": ["<exact log/deploy/incident evidence cited>"]
}}"""

    start = time.perf_counter()
    response = llm.invoke(prompt)
    latency = round(time.perf_counter() - start, 3)

    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = parse_json_response(content)
    parsed["latency_sec"] = latency
    parsed["approx_tokens"] = _estimate_tokens(prompt) + _estimate_tokens(content)
    parsed["system"] = "graph_rag"
    return parsed