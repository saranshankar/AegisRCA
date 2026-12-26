import json
from pathlib import Path
from types import SimpleNamespace
import hashlib
from typing import List

from agents.verifier_agent import make_verifier_node
from agents.workflow import run_multi_agent
from rag.vector_store import VectorStore


class OfflineEmbedder:
    def __call__(self, input: List[str]) -> List[List[float]]:
        return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:16]] for t in input]

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "phase7_offline_embedder"


def test_hybrid_verifier_checks_ids_before_semantic_model():
    calls = {"count": 0}

    def semantic_fn(claim: str, evidence: str):
        calls["count"] += 1
        return {"label": "supported", "raw_output": "supported"}

    node = make_verifier_node(semantic_verifier=semantic_fn)
    state = {
        "log_items": [{"id": "log-0", "text": "[log-0] paymentservice timeout after 50ms"}],
        "metric_items": [],
        "trace_items": [],
        "deploy_items": [],
        "retry_count": 0,
        "max_retries": 2,
        "hypothesis": {
            "status": "diagnosed",
            "root_cause_service": "paymentservice",
            "claims": [{"text": "Fake claim", "evidence_ids": ["fake-999"]}],
        },
    }
    res = node(state)
    assert res["verified"] is False
    # Fake ID must be blocked at Layer 1 without even invoking the semantic model
    assert calls["count"] == 0


def test_hybrid_verifier_rejects_real_id_when_lora_says_not_supported():
    def reject_fn(claim: str, evidence: str):
        assert "timeout after 50ms" in evidence
        return {"label": "not_supported", "raw_output": "not_supported"}

    node = make_verifier_node(semantic_verifier=reject_fn)
    state = {
        "log_items": [{"id": "log-0", "text": "[log-0] paymentservice timeout after 50ms"}],
        "metric_items": [],
        "trace_items": [],
        "deploy_items": [],
        "retry_count": 0,
        "max_retries": 2,
        "hypothesis": {
            "status": "diagnosed",
            "root_cause_service": "cartservice",
            "claims": [{"text": "cartservice crashed with OOM", "evidence_ids": ["log-0"]}],
        },
    }
    res = node(state)
    assert res["verified"] is False
    assert "not_supported" in res["verification_feedback"]


def test_hybrid_verifier_passes_when_both_id_and_semantic_pass(tmp_path: Path):
    inc = {
        "incident_id": "INC-HYBRID",
        "services": ["frontend", "paymentservice"],
        "dependencies": [["frontend", "paymentservice"]],
        "alert": {
            "id": "a-1",
            "service": "frontend",
            "timestamp": "2026-12-25T10:15:00Z",
            "message": "500 error",
            "severity": "critical",
        },
        "logs": [
            {
                "timestamp": "2026-12-25T10:14:00Z",
                "service": "paymentservice",
                "level": "ERROR",
                "message": "timeout after 50ms",
            }
        ],
        "metrics": [],
        "traces": [],
        "deployments": [],
        "past_incidents": [],
    }

    class FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "status": "diagnosed",
                        "root_cause_service": "paymentservice",
                        "fault_type": "timeout",
                        "confidence": 0.9,
                        "top_3_services": ["paymentservice"],
                        "causes": [
                            {
                                "rank": 1,
                                "service": "paymentservice",
                                "fault_type": "timeout",
                                "confidence": 0.9,
                                "claims": [{"text": "paymentservice timed out after 50ms", "evidence_ids": ["log-0"]}],
                            }
                        ],
                        "claims": [{"text": "paymentservice timed out after 50ms", "evidence_ids": ["log-0"]}],
                        "suggested_action": "Increase timeout after approval.",
                    }
                )
            )

    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        reset=False,
        embedding_function=OfflineEmbedder(),
    )
    res = run_multi_agent(
        inc,
        llm=FakeLLM(),
        vector_store=vs,
        traces_dir=tmp_path / "traces",
        semantic_verifier=lambda claim, ev: {"label": "supported", "raw_output": "supported"},
    )
    assert res["verified"] is True
    assert res["status"] == "diagnosed"
    assert "LoRA semantic verification" in res["verification_feedback"]
