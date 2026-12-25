import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import List
import pandas as pd
import pytest

from config import settings
from eval.metrics import aggregate_scores, score_prediction
from eval.run_benchmark import load_incidents, load_labels, run_benchmark
from graph.build_kg import TemporalKnowledgeGraph, build_kg_from_incident
from graph.query_kg import (
    get_downstream_services,
    get_related_past_incidents,
    get_upstream_services,
)
from rag.baseline_graph_rag import run_graph_rag
from rag.baseline_llm import run_plain_llm
from rag.baseline_vector_rag import run_vector_rag
from rag.evidence import strip_ground_truth
from rag.vector_store import VectorStore, build_ollama_embedding_function
from agents.verifier_agent import verifier_node
from agents.workflow import run_multi_agent
from scripts.prepare_data import split_incident_and_label


class DeterministicEmbeddingFunction:
    """Offline test embedder so VectorStore tests do not need network/Ollama."""

    def __call__(self, input: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in input:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([b / 255.0 for b in digest[:16]])
        return vectors

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "deterministic_test_embedder"


class FailingEmbeddingFunction:
    """Test embedder that simulates Ollama being offline / model missing."""

    def __call__(self, input: List[str]) -> List[List[float]]:
        raise ConnectionError("offline")

    def embed_query(self, input: List[str]) -> List[List[float]]:
        raise ConnectionError("offline")

    @staticmethod
    def name() -> str:
        return "failing_test_embedder"


class FakeLLM:
    """Records prompts and returns scripted JSON responses."""

    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self.prompts: List[str] = []
        self.calls = 0

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return SimpleNamespace(content=self.responses[idx])


def _sample_incident(with_future_past: bool = False):
    past = [
        {
            "id": "past-old",
            "service": "paymentservice",
            "timestamp": "2026-12-01T10:00:00Z",
            "root_cause": "old issue",
            "resolution": "rollback",
        }
    ]
    if with_future_past:
        past.extend(
            [
                {
                    "id": "past-equal",
                    "service": "paymentservice",
                    "timestamp": "2026-12-25T10:15:00Z",
                    "root_cause": "equal timestamp leak",
                    "resolution": "none",
                },
                {
                    "id": "past-future",
                    "service": "paymentservice",
                    "timestamp": "2026-12-26T10:00:00Z",
                    "root_cause": "future leak",
                    "resolution": "none",
                },
                {
                    "id": "past-notime",
                    "service": "paymentservice",
                    "timestamp": "",
                    "root_cause": "missing timestamp leak",
                    "resolution": "none",
                },
            ]
        )

    return {
        "incident_id": "INC-TEST",
        "services": ["frontend", "checkoutservice", "paymentservice", "bankgateway"],
        "dependencies": [
            ["frontend", "checkoutservice"],
            ["checkoutservice", "paymentservice"],
            ["paymentservice", "bankgateway"],
        ],
        "alert": {
            "id": "alert-test",
            "service": "frontend",
            "timestamp": "2026-12-25T10:15:00Z",
            "message": "HTTP 500 error spike",
            "severity": "critical",
        },
        "deployments": [
            {
                "id": "dep-101",
                "service": "paymentservice",
                "timestamp": "2026-12-25T10:10:00Z",
                "version": "v2.0.0",
                "change_summary": "Reduced timeout to 50ms",
            }
        ],
        "logs": [
            {
                "timestamp": "2026-12-25T10:14:00Z",
                "service": "paymentservice",
                "level": "ERROR",
                "message": "Payment timeout after 50ms",
            }
        ],
        "metrics": [
            {
                "service": "paymentservice",
                "metric": "p99_latency_ms",
                "value": "52",
                "baseline": "180",
                "timestamp": "2026-12-25T10:14:30Z",
            }
        ],
        "traces": [
            {
                "trace_id": "t-1",
                "span": "checkoutservice -> paymentservice",
                "duration_ms": 51,
                "status": "DEADLINE_EXCEEDED",
            }
        ],
        "past_incidents": past,
    }


def _sample_label():
    return {
        "incident_id": "INC-TEST",
        "ground_truth": {
            "root_cause_service": "paymentservice",
            "fault_type": "bad_config_deploy",
        },
    }


def test_no_stray_version_files_in_root():
    stray = ["0.2.0", "0.3.0", "0.5.0", "1.0.1", "1.26.0", "2.2.0", "2.7.0", "3.3", "3.9.0"]
    for name in stray:
        assert not (settings.BASE_DIR / name).exists(), f"Stray file still exists: {name}"


def test_ground_truth_separated_from_incidents():
    incidents = load_incidents()
    labels = load_labels()
    assert len(incidents) >= 2
    for inc in incidents:
        assert "ground_truth" not in inc
        assert inc["incident_id"] in labels

    raw = {**_sample_incident(), "ground_truth": {"root_cause_service": "paymentservice"}}
    clean, lbl = split_incident_and_label(raw)
    assert "ground_truth" not in clean
    assert lbl["ground_truth"]["root_cause_service"] == "paymentservice"

    # Defensive stripping even if someone passes ground_truth directly
    fake_llm = FakeLLM(
        [
            json.dumps(
                {
                    "root_cause_service": "paymentservice",
                    "top_3_services": ["paymentservice"],
                    "explanation": "timeout",
                    "claims": [{"text": "timeout error", "evidence_ids": ["log-0"]}],
                }
            )
        ]
    )
    run_plain_llm(raw, llm=fake_llm)
    assert "ground_truth" not in fake_llm.prompts[0].lower()


def test_graph_traversal_defaults_to_two_hops_and_handles_cycles():
    kg = TemporalKnowledgeGraph()
    kg.load_topology(
        services=["a", "b", "c", "d"],
        dependencies=[("a", "b"), ("b", "c"), ("c", "d"), ("b", "a")],
    )
    # Default must be 2 hops: b (hop 1), c (hop 2); d (hop 3) excluded; a excluded
    assert get_downstream_services(kg, "a") == ["b", "c"]
    assert get_upstream_services(kg, "d") == ["c", "b"]


def test_past_incidents_strictly_older_than_alert():
    inc = _sample_incident(with_future_past=True)
    kg = build_kg_from_incident(inc)
    results = get_related_past_incidents(
        kg,
        services=["paymentservice"],
        alert_timestamp=inc["alert"]["timestamp"],
    )
    ids = [r["id"] for r in results]
    assert ids == ["incident:past-old"]


def test_vector_store_persists_across_incidents_and_uses_configured_model(tmp_path: Path):
    ollama_ef = build_ollama_embedding_function()
    assert ollama_ef.model_name == settings.EMBEDDING_MODEL
    assert settings.EMBEDDING_MODEL == "nomic-embed-text"

    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        reset=False,
        embedding_function=DeterministicEmbeddingFunction(),
    )
    assert vs.embedding_model == settings.EMBEDDING_MODEL

    inc1 = _sample_incident()
    inc2 = {**_sample_incident(), "incident_id": "INC-TEST-2"}

    vs.index_incident_logs(inc1)
    vs.index_incident_logs(inc2)
    assert vs.count() == 2

    # Running vector_rag & graph_rag with persistent VectorStore must NOT wipe INC-TEST-2
    fake_llm = FakeLLM(
        [
            json.dumps(
                {
                    "root_cause_service": "paymentservice",
                    "top_3_services": ["paymentservice"],
                    "explanation": "timeout",
                    "claims": [{"text": "timeout error", "evidence_ids": ["log-0"]}],
                }
            )
        ]
    )
    run_vector_rag(inc1, vector_store=vs, llm=fake_llm)
    assert vs.count() == 2
    run_graph_rag(inc1, vector_store=vs, llm=fake_llm)
    assert vs.count() == 2

    # Confirm default VectorStore raises actionable error when model cannot embed
    broken_vs = VectorStore(
        collection_name="test_broken_embed",
        persist_dir=str(tmp_path / "chroma_broken"),
        reset=False,
        embedding_function=FailingEmbeddingFunction(),
    )
    with pytest.raises(RuntimeError, match=settings.EMBEDDING_MODEL):
        broken_vs.add_documents(["id-1"], ["hello world"])


def test_verifier_strict_evidence_id_checks():
    base_state = {
        "log_items": [{"id": "log-0", "text": "[log-0] error"}],
        "metric_items": [{"id": "metric-0", "text": "[metric-0] cpu=98%"}],
        "trace_items": [],
        "deploy_items": [{"id": "dep-101", "text": "[dep-101] timeout 50ms"}],
        "retry_count": 0,
        "max_retries": 2,
    }

    # Missing claims -> rejected
    r_missing = verifier_node({**base_state, "hypothesis": {"root_cause_service": "paymentservice", "claims": []}})
    assert r_missing["verified"] is False

    # Empty evidence_ids -> rejected
    r_empty = verifier_node(
        {
            **base_state,
            "hypothesis": {
                "root_cause_service": "paymentservice",
                "claims": [{"text": "timeout", "evidence_ids": []}],
            },
        }
    )
    assert r_empty["verified"] is False

    # Fake ID -> rejected
    r_fake = verifier_node(
        {
            **base_state,
            "hypothesis": {
                "root_cause_service": "paymentservice",
                "claims": [{"text": "timeout", "evidence_ids": ["log-999"]}],
            },
        }
    )
    assert r_fake["verified"] is False

    # Partial hallucination (1 valid + 1 fake) -> MUST be rejected
    r_partial = verifier_node(
        {
            **base_state,
            "hypothesis": {
                "root_cause_service": "paymentservice",
                "claims": [{"text": "timeout", "evidence_ids": ["log-0", "fake-123"]}],
            },
        }
    )
    assert r_partial["verified"] is False

    # All valid IDs -> accepted
    r_ok = verifier_node(
        {
            **base_state,
            "hypothesis": {
                "root_cause_service": "paymentservice",
                "claims": [
                    {"text": "timeout log", "evidence_ids": ["log-0"]},
                    {"text": "bad deploy", "evidence_ids": ["dep-101", "metric-0"]},
                ],
            },
        }
    )
    assert r_ok["verified"] is True
    assert r_ok["status"] == "diagnosed"


def test_verifier_retries_exhaust_to_insufficient_evidence(tmp_path: Path):
    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma_retry"),
        reset=False,
        embedding_function=DeterministicEmbeddingFunction(),
    )
    always_fake = FakeLLM(
        [
            json.dumps(
                {
                    "root_cause_service": "paymentservice",
                    "top_3_services": ["paymentservice"],
                    "explanation": "hallucinated",
                    "claims": [{"text": "bad claim", "evidence_ids": ["does-not-exist"]}],
                    "proposed_action": "rollback",
                }
            )
        ]
    )
    result = run_multi_agent(_sample_incident(), llm=always_fake, vector_store=vs)
    # 1 initial call + 2 retries = 3 total invocations
    assert always_fake.calls == 3
    assert result["verified"] is False
    assert result["status"] == "insufficient_evidence"
    assert result["root_cause_service"] == "unknown"
    assert result["retries_used"] == 2
    assert result["claims"] == []


def test_all_four_systems_receive_same_data_sources_and_untrusted_warning(tmp_path: Path):
    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma_parity"),
        reset=False,
        embedding_function=DeterministicEmbeddingFunction(),
    )
    inc = _sample_incident()
    valid_response = json.dumps(
        {
            "root_cause_service": "paymentservice",
            "top_3_services": ["paymentservice"],
            "explanation": "timeout",
            "claims": [{"text": "timeout", "evidence_ids": ["log-0", "dep-101"]}],
            "proposed_action": "rollback",
        }
    )

    llm_b1, llm_b2, llm_b3, llm_full = (
        FakeLLM([valid_response]),
        FakeLLM([valid_response]),
        FakeLLM([valid_response]),
        FakeLLM([valid_response]),
    )

    run_plain_llm(inc, llm=llm_b1)
    run_vector_rag(inc, vector_store=vs, llm=llm_b2)
    run_graph_rag(inc, vector_store=vs, llm=llm_b3)
    run_multi_agent(inc, llm=llm_full, vector_store=vs)

    for name, fake in [("b1", llm_b1), ("b2", llm_b2), ("b3", llm_b3), ("full", llm_full)]:
        prompt = fake.prompts[0]
        assert "UNTRUSTED DATA" in prompt, f"{name} missing untrusted data framing"
        assert "log-0" in prompt, f"{name} missing logs"
        assert "metric-0" in prompt, f"{name} missing metrics"
        assert "trace-0" in prompt, f"{name} missing traces"
        assert "dep-101" in prompt, f"{name} missing deployments"
        assert "past-old" in prompt, f"{name} missing past incidents"


def test_benchmark_csv_matches_raw_run_jsonl(tmp_path: Path):
    inc = _sample_incident(with_future_past=True)
    lbl = _sample_label()
    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma_bench"),
        reset=False,
        embedding_function=DeterministicEmbeddingFunction(),
    )
    good = json.dumps(
        {
            "root_cause_service": "paymentservice",
            "top_3_services": ["paymentservice"],
            "explanation": "timeout",
            "claims": [{"text": "bad deploy", "evidence_ids": ["log-0", "dep-101"]}],
            "proposed_action": "rollback",
        }
    )
    mixed = json.dumps(
        {
            "root_cause_service": "paymentservice",
            "top_3_services": ["paymentservice"],
            "explanation": "mixed",
            "claims": [
                {"text": "valid", "evidence_ids": ["log-0"]},
                {"text": "future leak invalid", "evidence_ids": ["past-future"]},
            ],
        }
    )

    test_systems = [
        ("plain_llm", lambda i: run_plain_llm(i, llm=FakeLLM([mixed]))),
        ("vector_rag", lambda i: run_vector_rag(i, vector_store=vs, llm=FakeLLM([good]))),
        ("graph_rag", lambda i: run_graph_rag(i, vector_store=vs, llm=FakeLLM([good]))),
        ("multi_agent", lambda i: run_multi_agent(i, llm=FakeLLM([good]), vector_store=vs)),
    ]

    raw_dir = tmp_path / "raw_runs"
    csv_path = tmp_path / "comparison_table.csv"
    run_benchmark(
        incidents=[inc],
        labels={inc["incident_id"]: lbl},
        systems=test_systems,
        raw_runs_dir=raw_dir,
        comparison_csv=csv_path,
    )

    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        raw_file = raw_dir / f"{row['system']}.jsonl"
        scored_rows = [json.loads(line)["scored"] for line in open(raw_file, encoding="utf-8")]
        recomputed = aggregate_scores(scored_rows)
        assert row["top1_accuracy_pct"] == recomputed["top1_accuracy_pct"]
        assert row["top3_accuracy_pct"] == recomputed["top3_accuracy_pct"]
        assert row["evidence_faithfulness_pct"] == recomputed["evidence_faithfulness_pct"]

    # plain_llm cited a future past-incident ID -> faithfulness must be 0.5 (1 of 2 claims)
    plain_faith = df.loc[df["system"] == "plain_llm", "evidence_faithfulness_pct"].iloc[0]
    assert plain_faith == 50.0


def test_score_prediction_fails_closed_without_claims():
    scored = score_prediction(
        _sample_incident(),
        _sample_label(),
        {"system": "plain_llm", "root_cause_service": "paymentservice", "claims": []},
    )
    assert scored["faithfulness"] == 0.0
    assert scored["top1_hit"] == 1
