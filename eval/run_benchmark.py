import json
import pandas as pd
from config import settings
from eval.metrics import aggregate_scores, score_prediction
from rag.baseline_llm import run_plain_llm
from rag.baseline_vector_rag import run_vector_rag
from rag.baseline_graph_rag import run_graph_rag
from agents.workflow import run_multi_agent


SYSTEMS = [
    ("plain_llm", run_plain_llm),
    ("vector_rag", run_vector_rag),
    ("graph_rag", run_graph_rag),
    ("multi_agent", run_multi_agent),
]


def load_incidents():
    incidents = []
    with open(settings.INCIDENTS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                incidents.append(json.loads(line))
    return incidents


def main() -> None:
    incidents = load_incidents()
    print(f"Loaded {len(incidents)} incident(s) from {settings.INCIDENTS_FILE}")

    summary_rows = []

    for sys_name, runner in SYSTEMS:
        print(f"\n=== Running {sys_name} ===")
        raw_path = settings.RAW_RUNS_DIR / f"{sys_name}.jsonl"
        scored_rows = []

        with open(raw_path, "w", encoding="utf-8") as out_f:
            for inc in incidents:
                pred = runner(inc)
                scored = score_prediction(inc, pred)
                scored_rows.append(scored)

                record = {**pred, "scored": scored}
                out_f.write(json.dumps(record) + "\n")
                print(
                    f"  {inc['incident_id']}: pred={scored['pred_service']} "
                    f"(true={scored['true_service']}) "
                    f"top1={scored['top1_hit']} faith={scored['faithfulness']} "
                    f"lat={scored['latency_sec']}s"
                )

        summary_rows.append(aggregate_scores(scored_rows))

    df = pd.DataFrame(summary_rows)
    df.to_csv(settings.COMPARISON_CSV, index=False)
    print("\n=== 4-WAY COMPARISON TABLE ===")
    print(df.to_string(index=False))
    print(f"\nSaved CSV to: {settings.COMPARISON_CSV}")


if __name__ == "__main__":
    main()