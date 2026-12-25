import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import pandas as pd
from config import settings
from core.prompts import get_prompt_hashes
from eval.metrics import aggregate_scores, score_prediction
from rag.evidence import strip_ground_truth
from rag.baseline_llm import run_plain_llm
from rag.baseline_vector_rag import run_vector_rag
from rag.baseline_graph_rag import run_graph_rag
from agents.workflow import run_multi_agent


SYSTEMS: List[Tuple[str, Callable[..., Dict[str, Any]]]] = [
    ("plain_llm", run_plain_llm),
    ("vector_rag", run_vector_rag),
    ("graph_rag", run_graph_rag),
    ("multi_agent", run_multi_agent),
]


def load_incidents(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load incidents from JSONL and defensively strip any ground_truth key."""
    incidents_path = path or settings.INCIDENTS_FILE
    incidents: List[Dict[str, Any]] = []
    with open(incidents_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                incidents.append(strip_ground_truth(json.loads(line)))
    return incidents


def load_labels(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load ground-truth labels keyed by incident_id."""
    labels_path = path or settings.LABELS_FILE
    labels: Dict[str, Dict[str, Any]] = {}
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                labels[row["incident_id"]] = row
    return labels


def run_benchmark(
    incidents: Optional[List[Dict[str, Any]]] = None,
    labels: Optional[Dict[str, Dict[str, Any]]] = None,
    systems: Optional[List[Tuple[str, Callable[..., Dict[str, Any]]]]] = None,
    raw_runs_dir: Optional[Path] = None,
    comparison_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Run all systems on label-free incidents and write matching raw JSONL + summary CSV."""
    active_incidents = incidents if incidents is not None else load_incidents()
    active_labels = labels if labels is not None else load_labels()
    active_systems = systems if systems is not None else SYSTEMS
    out_raw_dir = raw_runs_dir or settings.RAW_RUNS_DIR
    out_csv = comparison_csv or settings.COMPARISON_CSV

    out_raw_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []

    for sys_name, runner in active_systems:
        print(f"\n=== Running {sys_name} ===")
        raw_path = out_raw_dir / f"{sys_name}.jsonl"
        scored_rows: List[Dict[str, Any]] = []
        raw_records: List[Dict[str, Any]] = []

        for inc in active_incidents:
            inc_id = inc["incident_id"]
            if inc_id not in active_labels:
                raise KeyError(f"Missing ground-truth label for incident '{inc_id}'")

            # Agents only ever receive a label-free copy
            clean_inc = strip_ground_truth(inc)
            pred = runner(clean_inc)
            pred.setdefault("system", sys_name)

            # Scoring reads the separate label file
            scored = score_prediction(clean_inc, active_labels[inc_id], pred)
            scored_rows.append(scored)
            raw_records.append({**pred, "scored": scored})

            print(
                f"  {inc_id}: status={scored['status']} pred={scored['pred_service']} "
                f"(true={scored['true_service']}) "
                f"top1={scored['top1_hit']} faith={scored['faithfulness']} "
                f"lat={scored['latency_sec']}s"
            )

        with open(raw_path, "w", encoding="utf-8") as out_f:
            for record in raw_records:
                out_f.write(json.dumps(record) + "\n")

        summary_rows.append(aggregate_scores(scored_rows))

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_csv, index=False)

    # Record reproducibility metadata alongside evaluation output (NFR-06)
    meta_path = out_csv.with_suffix(".metadata.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "model_name": settings.MODEL_NAME,
                "embedding_model": settings.EMBEDDING_MODEL,
                "temperature": settings.LLM_TEMPERATURE,
                "cost_per_1k_tokens_usd": settings.COST_PER_1K_TOKENS_USD,
                "max_verify_retries": settings.MAX_VERIFY_RETRIES,
                "max_tool_calls": settings.MAX_TOOL_CALLS,
                "max_tokens_per_run": settings.MAX_TOKENS_PER_RUN,
                "max_duration_s": settings.MAX_DURATION_S,
                "kg_max_hops": settings.KG_MAX_HOPS,
                "rag_top_k": settings.RAG_TOP_K,
                "prompt_hashes": get_prompt_hashes(),
                "n_incidents": len(active_incidents),
            },
            mf,
            indent=2,
        )
    return df


def main() -> None:
    incidents = load_incidents()
    labels = load_labels()
    print(f"Loaded {len(incidents)} incident(s) from {settings.INCIDENTS_FILE}")
    print(f"Loaded {len(labels)} label(s) from {settings.LABELS_FILE}")

    df = run_benchmark(incidents=incidents, labels=labels)
    print("\n=== 4-WAY COMPARISON TABLE ===")
    print(df.to_string(index=False))
    print(f"\nSaved CSV to: {settings.COMPARISON_CSV}")


if __name__ == "__main__":
    main()
