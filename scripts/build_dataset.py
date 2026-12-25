"""Build the stratified 60-case IncidentGraph dataset (23 dev / 37 test).

PRD Section 10 target:
- Fault cases:   10 fault types x 5 runs = 50 (2 dev + 3 test per fault type = 20 dev / 30 test)
- Healthy cases: 10 runs (3 dev + 7 test)
- Total:         60 cases (23 dev / 37 test)

Guarantees:
- Zero `ground_truth` inside `dev_cases.jsonl` or `test_cases.jsonl`.
- Zero overlap between dev and test sets.
- Writes `dataset_manifest.json` documenting provenance and data availability.
- Fails explicitly if real input cases are insufficient (never fabricates fake cases).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from config import settings
from rag.evidence import strip_ground_truth


def load_case_and_label_pairs(cases_dir: Path, labels_dir: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for case_path in sorted(cases_dir.glob("*.json")):
        with open(case_path, "r", encoding="utf-8") as f:
            case = strip_ground_truth(json.load(f))
        inc_id = case["incident_id"]

        label_path = labels_dir / f"{inc_id}.label.json"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file for case '{inc_id}': {label_path}")

        with open(label_path, "r", encoding="utf-8") as f:
            label = json.load(f)
        if label.get("incident_id") != inc_id:
            raise ValueError(f"Label incident_id mismatch for '{inc_id}'")

        if "provenance" not in case:
            raise ValueError(f"Case '{inc_id}' is missing required 'provenance' field")

        pairs.append((case, label))
    return pairs


def stratified_split(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    n_fault_types: int = 10,
    runs_per_fault: int = 5,
    dev_per_fault: int = 2,
    healthy_total: int = 10,
    healthy_dev: int = 3,
    seed: int = 42,
) -> Tuple[
    List[Tuple[Dict[str, Any], Dict[str, Any]]],
    List[Tuple[Dict[str, Any], Dict[str, Any]]],
    Dict[str, Any],
]:
    """Select and split cases into exact stratified dev/test sets."""
    rng = random.Random(seed)
    by_fault: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    healthy: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for pair in pairs:
        gt = pair[1]["ground_truth"]
        if gt.get("is_healthy") or gt.get("fault_type") == "healthy":
            healthy.append(pair)
        else:
            by_fault[str(gt["fault_type"]).lower()].append(pair)

    eligible_faults = sorted(ft for ft, items in by_fault.items() if len(items) >= runs_per_fault)
    if len(eligible_faults) < n_fault_types:
        available_summary = {k: len(v) for k, v in sorted(by_fault.items())}
        raise ValueError(
            f"Need {n_fault_types} fault types with >= {runs_per_fault} runs each; "
            f"found {len(eligible_faults)}. Available fault counts: {available_summary}"
        )
    if len(healthy) < healthy_total:
        raise ValueError(f"Need >= {healthy_total} healthy cases; found {len(healthy)}.")

    chosen_faults = eligible_faults[:n_fault_types]
    dev_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    test_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for ft in chosen_faults:
        items = list(by_fault[ft])
        rng.shuffle(items)
        selected = items[:runs_per_fault]
        dev_pairs.extend(selected[:dev_per_fault])
        test_pairs.extend(selected[dev_per_fault:])

    rng.shuffle(healthy)
    chosen_healthy = healthy[:healthy_total]
    dev_pairs.extend(chosen_healthy[:healthy_dev])
    test_pairs.extend(chosen_healthy[healthy_dev:])

    # Safety assertions: zero overlap
    dev_ids = {c["incident_id"] for c, _ in dev_pairs}
    test_ids = {c["incident_id"] for c, _ in test_pairs}
    if dev_ids & test_ids:
        raise AssertionError(f"Dev/test leakage detected: {dev_ids & test_ids}")

    # Summarize data availability honestly
    availability_counts: Dict[str, int] = defaultdict(int)
    sources: Dict[str, int] = defaultdict(int)
    for case, _ in dev_pairs + test_pairs:
        sources[case["provenance"].get("source", "unknown")] += 1
        for dtype, meta in case.get("data_availability", {}).items():
            if isinstance(meta, dict) and meta.get("available"):
                availability_counts[dtype] += 1

    manifest = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "total_cases": len(dev_pairs) + len(test_pairs),
        "dev_cases": len(dev_pairs),
        "test_cases": len(test_pairs),
        "fault_types": chosen_faults,
        "runs_per_fault": runs_per_fault,
        "healthy_total": healthy_total,
        "healthy_dev": healthy_dev,
        "healthy_test": healthy_total - healthy_dev,
        "sources": dict(sources),
        "data_availability_counts": dict(availability_counts),
    }
    return dev_pairs, test_pairs, manifest


def write_split_outputs(
    dev_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    test_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    manifest: Dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, pairs in (("dev", dev_pairs), ("test", test_pairs)):
        with open(out_dir / f"{split_name}_cases.jsonl", "w", encoding="utf-8") as cf, open(
            out_dir / f"{split_name}_labels.jsonl", "w", encoding="utf-8"
        ) as lf:
            for case, label in pairs:
                cf.write(json.dumps(strip_ground_truth(case)) + "\n")
                lf.write(json.dumps(label) + "\n")

    with open(out_dir / "dataset_manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified 23 dev / 37 test IncidentGraph dataset.")
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=settings.PROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = load_case_and_label_pairs(args.cases_dir, args.labels_dir)
    dev_pairs, test_pairs, manifest = stratified_split(pairs, seed=args.seed)
    write_split_outputs(dev_pairs, test_pairs, manifest, args.out_dir)

    print(
        f"Built dataset: {manifest['total_cases']} cases "
        f"({manifest['dev_cases']} dev, {manifest['test_cases']} test)"
    )
    print(f"Manifest saved to: {args.out_dir / 'dataset_manifest.json'}")


if __name__ == "__main__":
    main()
