import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
import pandas as pd
import yaml

from config import settings
from eval.ablations import run_without_graph, run_without_verifier
from eval.run_benchmark import load_incidents
from eval.stats import (
    bootstrap_ci_by_case,
    export_claim_audit_sample,
    percentile,
    score_full_prd_metrics,
)
from graph.build_kg import TemporalKnowledgeGraph
from graph.neo4j_store import Neo4jStore
from rag.vector_store import VectorStore
from scripts.plot_results import plot_comparison


class FakeSession:
    def __init__(self, queries: List[tuple[str, Dict[str, Any]]]) -> None:
        self.queries = queries

    def run(self, cypher: str, **params):
        self.queries.append((cypher, params))
        return [{"id": "incident:past-01", "service": "paymentservice", "timestamp": "2026-11-01T00:00:00Z"}]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeDriver:
    def __init__(self) -> None:
        self.queries: List[tuple[str, Dict[str, Any]]] = []

    def session(self):
        return FakeSession(self.queries)

    def close(self) -> None:
        pass


class OfflineEmbedder:
    def __call__(self, input: List[str]) -> List[List[float]]:
        return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:16]] for t in input]

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "phase5_offline_embedder"


class ScriptedLLM:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload

    def invoke(self, prompt: str):
        return SimpleNamespace(content=json.dumps(self.payload))


def test_neo4j_adapter_uses_idempotent_merge_and_strict_past_filter():
    driver = FakeDriver()
    store = Neo4jStore(driver=driver)

    store.ensure_constraints()
    assert all("IF NOT EXISTS" in q for q, _ in driver.queries)

    kg = TemporalKnowledgeGraph()
    kg.ingest_incident(load_incidents()[0], runbooks=[{"id": "rb-1", "title": "RB", "service": "paymentservice"}])
    counts = store.sync_from_kg(kg)
    assert counts["nodes_merged"] == kg.node_count()
    assert counts["edges_merged"] == kg.edge_count()

    write_queries = [q for q, _ in driver.queries if "MERGE" in q]
    assert len(write_queries) == kg.node_count() + kg.edge_count()

    results = store.find_similar_past_incidents(["paymentservice"], "2026-12-25T10:15:00Z", limit=5)
    assert len(results) == 1
    sim_query, sim_params = driver.queries[-1]
    assert "i.timestamp < $alert_timestamp" in sim_query
    assert sim_params["alert_timestamp"] == "2026-12-25T10:15:00Z"


def test_stats_bootstrap_ci_false_alarms_and_audit_export(tmp_path: Path):
    assert percentile([10, 20, 30, 40, 50], 50) == 30
    assert percentile([10, 20, 30, 40, 50], 95) >= 40

    lo, hi = bootstrap_ci_by_case([100.0, 100.0, 0.0, 100.0, 50.0], n_bootstrap=500, seed=7)
    assert 0.0 <= lo <= 70.0 <= hi <= 100.0

    labels = {
        "F1": {"ground_truth": {"is_healthy": False, "root_cause_service": "svc-a", "fault_type": "cpu"}},
        "F2": {"ground_truth": {"is_healthy": False, "root_cause_service": "svc-b", "fault_type": "mem"}},
        "H1": {"ground_truth": {"is_healthy": True, "root_cause_service": "none", "fault_type": "healthy"}},
    }
    records = [
        {"system": "multi_agent", "incident_id": "F1", "status": "diagnosed", "top1_hit": 1, "top3_hit": 1, "pred_fault_type": "cpu", "total_claims": 2, "valid_claims": 2, "latency_sec": 10.0, "cost_usd": 0.01},
        {"system": "multi_agent", "incident_id": "F1", "status": "diagnosed", "top1_hit": 1, "top3_hit": 1, "pred_fault_type": "cpu", "total_claims": 2, "valid_claims": 2, "latency_sec": 12.0, "cost_usd": 0.01},
        {"system": "multi_agent", "incident_id": "F2", "status": "diagnosed", "top1_hit": 0, "top3_hit": 1, "pred_fault_type": "cpu", "total_claims": 2, "valid_claims": 1, "latency_sec": 20.0, "cost_usd": 0.02},
        {"system": "multi_agent", "incident_id": "H1", "status": "diagnosed", "top1_hit": 0, "top3_hit": 0, "pred_fault_type": "cpu", "total_claims": 1, "valid_claims": 1, "latency_sec": 5.0, "cost_usd": 0.01},
    ]
    summary = score_full_prd_metrics(records, labels, n_bootstrap=200, seed=42)
    assert summary["n_fault_cases"] == 2
    assert summary["n_healthy_cases"] == 1
    assert summary["top1_accuracy_pct"] == 50.0
    assert summary["top3_accuracy_pct"] == 100.0
    assert summary["fault_type_accuracy_pct"] == 50.0
    assert summary["false_alarm_rate_pct"] == 100.0
    assert summary["grounded_claim_rate_pct"] == round(100.0 * 6 / 7, 1)

    audit_csv = tmp_path / "claim_audit_sample.csv"
    raw = [
        {
            "system": "multi_agent",
            "incident_id": "F1",
            "claims": [{"text": f"claim {i}", "evidence_ids": ["log-0"]} for i in range(60)],
        }
    ]
    n_exported = export_claim_audit_sample(raw, {"F1": {"log-0": "raw log text"}}, audit_csv, sample_size=50)
    assert n_exported == 50
    with open(audit_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    assert rows[0]["evidence_text"] == "raw log text"


def test_ablation_runners_isolate_verifier_and_graph(tmp_path: Path):
    inc = load_incidents()[0]
    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma_ablation"),
        reset=False,
        embedding_function=OfflineEmbedder(),
    )

    # Without verifier: even a fake evidence ID slips through (proves ablation really disables verifier!)
    fake_llm = ScriptedLLM(
        {
            "status": "diagnosed",
            "root_cause_service": "paymentservice",
            "top_3_services": ["paymentservice"],
            "claims": [{"text": "bad", "evidence_ids": ["fake-999"]}],
        }
    )
    res_no_ver = run_without_verifier(inc, llm=fake_llm, vector_store=vs)
    assert res_no_ver["system"] == "ablation_no_verifier"
    assert res_no_ver["verified"] is True
    assert res_no_ver["root_cause_service"] == "paymentservice"

    # Without graph: valid citation still passes verifier
    good_llm = ScriptedLLM(
        {
            "status": "diagnosed",
            "root_cause_service": "paymentservice",
            "top_3_services": ["paymentservice"],
            "claims": [{"text": "ok", "evidence_ids": ["log-2"]}],
        }
    )
    res_no_graph = run_without_graph(inc, llm=good_llm, vector_store=vs)
    assert res_no_graph["system"] == "ablation_no_graph"
    assert res_no_graph["verified"] is True


def test_plot_results_creates_png_charts(tmp_path: Path):
    csv_path = tmp_path / "comparison_table.csv"
    pd.DataFrame(
        [
            {"system": "plain_llm", "top1_accuracy_pct": 25.0, "top3_accuracy_pct": 50.0, "grounded_claim_rate_pct": 40.0, "median_latency_sec": 10.0},
            {"system": "multi_agent", "top1_accuracy_pct": 75.0, "top3_accuracy_pct": 90.0, "grounded_claim_rate_pct": 96.0, "median_latency_sec": 30.0},
        ]
    ).to_csv(csv_path, index=False)

    outputs = plot_comparison(csv_path, tmp_path / "figs")
    assert len(outputs) == 2
    for p in outputs:
        assert p.exists() and p.stat().st_size > 1000


def test_deployment_files_ci_and_readme_match_actual_repo():
    base = settings.BASE_DIR
    assert (base / "Dockerfile").exists()
    assert (base / ".dockerignore").exists()
    assert (base / ".env.example").exists()

    compose = yaml.safe_load((base / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(compose["services"].keys()) == {"neo4j", "api", "ui"}

    ci = yaml.safe_load((base / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "test" in ci["jobs"]

    readme = (base / "README.md").read_text(encoding="utf-8")
    assert "<ElicitationsGroup" not in readme
    assert "backend/app/" not in readme
    assert "api/main.py" in readme or "api/" in readme
    assert "ui/app.py" in readme
    assert "pytest -v" in readme
