"""Run the real live 4-system Ollama benchmark on the diverse unseen Train Ticket RCAEval subset.

Key engineering safeguards for 4 GB VRAM laptops:
  - Phase A: Index runbooks + all case logs & cache `nomic-embed-text` ChromaDB searches
    to disk ONCE (`data/processed/rcaeval_bench_vector_cache.json`) — zero model swapping!
  - Phase B: Unload `nomic-embed-text`, run all 4 systems using `qwen2.5:3b-instruct`
    (`num_predict=512`, `timeout=90s` per call so no call can ever hang!).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from agents.workflow import run_multi_agent
from config import settings
from core.prompts import get_prompt_hashes
from eval.metrics import score_prediction
from eval.run_benchmark import load_incidents, load_labels
from eval.stats import score_full_prd_metrics
from rag.baseline_graph_rag import run_graph_rag
from rag.baseline_llm import run_plain_llm
from rag.baseline_vector_rag import run_vector_rag
from rag.evidence import strip_ground_truth
from rag.vector_store import VectorStore
from scripts.index_runbooks import index_runbooks
from scripts.plot_results import plot_comparison


class PrecomputedVectorStore:
    """Serves pre-computed `nomic-embed-text` ChromaDB search results without swapping Ollama models."""

    def __init__(self, cached_results: Dict[str, List[Dict[str, Any]]]) -> None:
        self.cached_results = cached_results

    def index_incident_logs(self, incident: Dict[str, Any]) -> int:
        return len(incident.get("logs", []))

    def search(
        self,
        query: str,
        top_k: int = settings.RAG_TOP_K,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        inc_id = (where or {}).get("incident_id", "")
        return list(self.cached_results.get(inc_id, []))[:top_k]


def _load_or_build_vector_cache(
    incidents: List[Dict[str, Any]],
    cache_path: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(inc["incident_id"] in cached for inc in incidents):
            print(f"Loaded cached nomic-embed-text searches from {cache_path}", flush=True)
            return cached

    print("\n=== Phase A: Indexing runbooks & logs with nomic-embed-text ===", flush=True)
    real_vs = VectorStore(collection_name="rcaeval_live_nomic_v2", reset=False)
    rb_count = index_runbooks(vector_store=real_vs)
    print(f"Indexed {rb_count} runbook(s).", flush=True)

    cached_searches: Dict[str, List[Dict[str, Any]]] = {}
    for inc in incidents:
        real_vs.index_incident_logs(inc)
        query = f"{inc['alert']['service']} {inc['alert']['message']}"
        cached_searches[inc["incident_id"]] = real_vs.search(
            query=query,
            top_k=settings.RAG_TOP_K,
            where={"incident_id": inc["incident_id"]},
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cached_searches), encoding="utf-8")
    print(f"Saved nomic-embed-text search cache to {cache_path}", flush=True)

    # Free VRAM before loading qwen2.5:3b-instruct
    subprocess.run(["ollama", "stop", settings.EMBEDDING_MODEL], capture_output=True)
    return cached_searches


def _safe_run(sys_name: str, runner, clean_inc: Dict[str, Any]) -> Dict[str, Any]:
    try:
        pred = runner(clean_inc)
        pred.setdefault("system", sys_name)
        return pred
    except Exception as exc:
        print(f"    [WARN] {sys_name} failed on {clean_inc['incident_id']}: {exc}", flush=True)
        return {
            "system": sys_name,
            "status": "insufficient_evidence",
            "root_cause_service": "unknown",
            "top_3_services": [],
            "claims": [],
            "latency_sec": 0.0,
            "approx_tokens": 0,
            "cost_usd": 0.0,
            "error": str(exc),
        }


def main() -> None:
    cases_path = settings.PROCESSED_DIR / "rcaeval_bench_cases.jsonl"
    labels_path = settings.PROCESSED_DIR / "rcaeval_bench_labels.jsonl"
    cache_path = settings.PROCESSED_DIR / "rcaeval_bench_vector_cache.json"
    raw_dir = settings.RESULTS_DIR / "rcaeval_live_raw_runs"
    csv_path = settings.RESULTS_DIR / "rcaeval_live_comparison.csv"
    meta_path = settings.RESULTS_DIR / "rcaeval_live_comparison.metadata.json"
    figs_dir = settings.FIGURES_DIR

    incidents = load_incidents(cases_path)
    labels = load_labels(labels_path)
    print(
        f"Loaded {len(incidents)} diverse real RCAEval RE2-TT case(s) | "
        f"model={settings.MODEL_NAME} | embed={settings.EMBEDDING_MODEL}",
        flush=True,
    )

    cached_searches = _load_or_build_vector_cache(incidents, cache_path)
    cached_vs = PrecomputedVectorStore(cached_searches)

    systems = [
        ("plain_llm", lambda inc: run_plain_llm(inc)),
        ("vector_rag", lambda inc: run_vector_rag(inc, vector_store=cached_vs)),
        ("graph_rag", lambda inc: run_graph_rag(inc, vector_store=cached_vs)),
        ("multi_agent", lambda inc: run_multi_agent(inc, vector_store=cached_vs, save_trace=True)),
    ]

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []

    for sys_name, runner in systems:
        print(f"\n=== Running {sys_name} ({len(incidents)} real cases) ===", flush=True)
        out_jsonl = raw_dir / f"{sys_name}.jsonl"
        scored_records: List[Dict[str, Any]] = []
        raw_records: List[Dict[str, Any]] = []

        for inc in incidents:
            clean_inc = strip_ground_truth(inc)
            inc_id = clean_inc["incident_id"]
            pred = _safe_run(sys_name, runner, clean_inc)

            scored = score_prediction(clean_inc, labels[inc_id], pred)
            scored["pred_fault_type"] = pred.get("fault_type", "")
            scored["cost_usd"] = float(pred.get("cost_usd", 0.0))
            scored_records.append(scored)
            raw_records.append({**pred, "scored": scored})

            print(
                f"  {inc_id}: status={scored['status']} pred={scored['pred_service']} "
                f"(true={scored['true_service']}) top1={scored['top1_hit']} "
                f"top3={scored['top3_hit']} faith={scored['faithfulness']} "
                f"lat={scored['latency_sec']}s",
                flush=True,
            )

        with open(out_jsonl, "w", encoding="utf-8") as f:
            for rec in raw_records:
                f.write(json.dumps(rec) + "\n")

        summary_rows.append(score_full_prd_metrics(scored_records, labels))

    df = pd.DataFrame(summary_rows)
    df.to_csv(csv_path, index=False)

    meta = {
        "dataset": "phamquiluan/RCAEval (RE2-TT, diverse unseen Train Ticket services, CC BY 4.0)",
        "model_name": settings.MODEL_NAME,
        "embedding_model": settings.EMBEDDING_MODEL,
        "temperature": settings.LLM_TEMPERATURE,
        "num_predict": 512,
        "timeout_s": 90.0,
        "n_cases": len(incidents),
        "prompt_hashes": get_prompt_hashes(),
        "kg_max_hops": settings.KG_MAX_HOPS,
        "rag_top_k": settings.RAG_TOP_K,
        "max_verify_retries": settings.MAX_VERIFY_RETRIES,
        "enable_lora_verifier": settings.ENABLE_LORA_VERIFIER,
        "data_note": "metrics + logs are real; traces, deployments, and past_incidents are unavailable in RCAEval RE2-TT.",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_paths = plot_comparison(csv_path, figs_dir)

    print("\n=== REAL 4-SYSTEM RCAEVAL RE2-TT COMPARISON TABLE ===", flush=True)
    print(df.to_string(index=False), flush=True)
    print(f"\nSaved CSV:  {csv_path}", flush=True)
    print(f"Saved Meta: {meta_path}", flush=True)
    print(f"Saved Figs: {[str(p) for p in plot_paths]}", flush=True)


if __name__ == "__main__":
    main()
