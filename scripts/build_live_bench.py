"""Build a compact, balanced, real RCAEval benchmark subset from unseen Train Ticket (RE2-TT).

Creates:
  - data/processed/rcaeval_bench_cases.jsonl  (label-free, opaque IDs)
  - data/processed/rcaeval_bench_labels.jsonl (ground truth stored separately)
  - data/processed/rcaeval_bench_manifest.json

Honesty guarantees:
  - Uses ONLY real downloaded metrics.parquet + logs.parquet + inject_time.txt.
  - Marks traces, deployments, and past_incidents as `available: false` (never fabricated).
  - Compact top-12 metrics & top-12 logs so local 3B Ollama runs cleanly inside 4 GB VRAM.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from scripts.convert_rcaeval import convert_rcaeval_case, discover_rcaeval_cases


def build_live_rcaeval_benchmark(
    rcaeval_dir: Path = Path("data/raw/rcaeval"),
    out_dir: Path = Path("data/processed"),
    per_fault: int = 2,
    n_healthy: int = 2,
    max_metrics: int = 12,
    max_logs: int = 12,
    system_prefix: str = "re2tt",
) -> Dict[str, Any]:
    all_dirs = [
        d for d in discover_rcaeval_cases(rcaeval_dir)
        if d.name.startswith(system_prefix)
        and (d / "metrics.parquet").exists()
        and (d / "logs.parquet").exists()
    ]
    if not all_dirs:
        raise FileNotFoundError(f"No complete {system_prefix} cases found under {rcaeval_dir}")

    # Group by fault type, ensuring diverse root-cause services across cases!
    by_fault: Dict[str, List[Path]] = defaultdict(list)
    for d in sorted(all_dirs):
        fault = d.name.split("_")[-2].lower()
        by_fault[fault].append(d)

    cases_out: List[Dict[str, Any]] = []
    labels_out: List[Dict[str, Any]] = []
    chosen_faults = sorted(by_fault.keys())
    used_services_per_fault: Dict[str, set[str]] = defaultdict(set)
    global_svc_counts: Dict[str, int] = defaultdict(int)

    idx = 0
    for fault in chosen_faults:
        candidates = list(by_fault[fault])
        # Pick up to `per_fault` cases preferring services not yet picked
        selected: List[Path] = []
        while len(selected) < per_fault and candidates:
            candidates.sort(
                key=lambda p: (
                    global_svc_counts["_".join(p.name.split("_")[1:-2])],
                    "_".join(p.name.split("_")[1:-2]) in used_services_per_fault[fault],
                    p.name,
                )
            )
            pick = candidates.pop(0)
            svc = "_".join(pick.name.split("_")[1:-2])
            selected.append(pick)
            used_services_per_fault[fault].add(svc)
            global_svc_counts[svc] += 1

        for cdir in selected:
            idx += 1
            opaque_id = f"RCA-B-{idx:03d}"
            case, label = convert_rcaeval_case(cdir, opaque_id=opaque_id, healthy=False, system_name="train_ticket")
            case["metrics"] = case["metrics"][:max_metrics]
            case["logs"] = case["logs"][:max_logs]
            case["data_availability"]["metrics"]["count"] = len(case["metrics"])
            case["data_availability"]["logs"]["count"] = len(case["logs"])
            cases_out.append(case)
            labels_out.append(label)

    # Extract real pre-fault healthy baselines (strictly t < inject_time)
    healthy_added = 0
    for fault in chosen_faults:
        if healthy_added >= n_healthy:
            break
        cdir = by_fault[fault][-1]
        opaque_id = f"RCA-H-{healthy_added + 1:03d}"
        h_case, h_label = convert_rcaeval_case(cdir, opaque_id=opaque_id, healthy=True, system_name="train_ticket")
        h_case["metrics"] = h_case["metrics"][:max_metrics]
        h_case["logs"] = h_case["logs"][:max_logs]
        if h_case["metrics"] or h_case["logs"]:
            cases_out.append(h_case)
            labels_out.append(h_label)
            healthy_added += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rcaeval_bench_cases.jsonl", "w", encoding="utf-8") as cf, open(
        out_dir / "rcaeval_bench_labels.jsonl", "w", encoding="utf-8"
    ) as lf:
        for c, l in zip(cases_out, labels_out):
            cf.write(json.dumps(c) + "\n")
            lf.write(json.dumps(l) + "\n")

    manifest = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "phamquiluan/RCAEval (RE2-TT, unseen system, CC BY 4.0)",
        "total_cases": len(cases_out),
        "fault_cases": len(cases_out) - healthy_added,
        "healthy_cases": healthy_added,
        "fault_types": chosen_faults,
        "per_fault": per_fault,
        "max_metrics_per_case": max_metrics,
        "max_logs_per_case": max_logs,
        "data_note": "metrics + logs are real; traces, deployments, and past_incidents are honestly marked unavailable.",
    }
    with open(out_dir / "rcaeval_bench_manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    return manifest


def main() -> None:
    manifest = build_live_rcaeval_benchmark()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
