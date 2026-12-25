import json
import re
import time
from typing import Any, Dict
from langchain_ollama import ChatOllama
from config import settings


def get_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.MODEL_NAME,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0,
    )


def parse_json_response(text: str) -> Dict[str, Any]:
    """Strip markdown fences and safely extract JSON from LLM output."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "root_cause_service": "unknown",
        "top_3_services": [],
        "explanation": cleaned[:500],
        "evidence": [],
    }


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def run_plain_llm(incident: Dict[str, Any]) -> Dict[str, Any]:
    """System 1: Plain LLM baseline (no logs retrieval, no knowledge graph)."""
    llm = get_llm()
    alert = incident["alert"]
    services = incident.get("services", [])

    prompt = f"""You are an SRE investigating a production outage.
Based ONLY on the alert and list of services below, guess the most likely root-cause service.

Alert Service: {alert['service']}
Alert Time: {alert['timestamp']}
Alert Message: {alert['message']}
Services: {', '.join(services)}

Respond with ONLY valid JSON in this exact format:
{{
  "root_cause_service": "<single service name>",
  "top_3_services": ["<svc1>", "<svc2>", "<svc3>"],
  "explanation": "<short reasoning>",
  "evidence": []
}}"""

    start = time.perf_counter()
    response = llm.invoke(prompt)
    latency = round(time.perf_counter() - start, 3)

    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = parse_json_response(content)
    parsed["latency_sec"] = latency
    parsed["approx_tokens"] = _estimate_tokens(prompt) + _estimate_tokens(content)
    parsed["system"] = "plain_llm"
    return parsed