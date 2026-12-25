"""Full PRD Section 11 statistical evaluation & human-audit sampling.

Reports:
- Top-1 / Top-3 root-cause accuracy (fault cases)
- Fault-type accuracy (fault cases)
- False alarm rate (healthy cases wrongly flagged as diagnosed faults)
- Grounded claim rate (valid claims / all claims)
- Median and 95th-percentile latency
- Average cost (USD)
- 95% confidence intervals via bootstrap resampling BY CASE (not by run!)
"""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 3)
    return round(ordered[f] * (c - k) + ordered[c] * (k - f), 3)


def bootstrap_ci_by_case(
    per_case_values: List[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval resampling by CASE."""
    if not per_case_values:
        return (0.0, 0.0)
    if len(per_case_values) == 1:
        val = round(per_case_values[0], 2)
        return (val, val)

    rng = random.Random(seed)
    n = len(per_case_values)
    means: List[float] = []
    for _ in range(n_bootstrap):
        sample = [per_case_values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()

    alpha = 1.0 - confidence
    lo_idx = max(0, int((alpha / 2.0) * len(means)))
    hi_idx = min(len(means) - 1, int((1.0 - alpha / 2.0) * len(means)))
    return (round(means[lo_idx], 2), round(means[hi_idx], 2))


def score_full_prd_metrics(
    scored_records: List[Dict[str, Any]],
    labels_by_id: Dict[str, Dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate multi-run records into full PRD Section 11 summary with case-level CIs."""
    if not scored_records:
        return {}

    by_case_fault: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_case_healthy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_latencies: List[float] = []
    all_costs: List[float] = []
    total_claims = 0
    valid_claims = 0

    for rec in scored_records:
        inc_id = rec["incident_id"]
        gt = labels_by_id[inc_id]["ground_truth"]
        is_healthy = bool(gt.get("is_healthy") or gt.get("fault_type") == "healthy")
        if is_healthy:
            by_case_healthy[inc_id].append(rec)
        else:
            by_case_fault[inc_id].append(rec)

        all_latencies.append(float(rec.get("latency_sec", rec.get("duration_s", 0.0))))
        all_costs.append(float(rec.get("cost_usd", 0.0)))
        total_claims += int(rec.get("total_claims", 0))
        valid_claims += int(rec.get("valid_claims", 0))

    # Average per case FIRST so bootstrap resamples by CASE, not by run
    case_top1 = [
        100.0 * sum(r.get("top1_hit", 0) for r in runs) / len(runs)
        for runs in by_case_fault.values()
    ]
    case_top3 = [
        100.0 * sum(r.get("top3_hit", 0) for r in runs) / len(runs)
        for runs in by_case_fault.values()
    ]
    case_fault_type = [
        100.0 * sum(
            1 for r in runs
            if str(r.get("pred_fault_type", "")).strip().lower()
            == str(labels_by_id[r["incident_id"]]["ground_truth"].get("fault_type", "")).strip().lower()
        ) / len(runs)
        for runs in by_case_fault.values()
    ]
    case_false_alarms = [
        100.0 * sum(1 for r in runs if r.get("status") == "diagnosed") / len(runs)
        for runs in by_case_healthy.values()
    ]

    top1_mean = round(sum(case_top1) / len(case_top1), 1) if case_top1 else 0.0
    top3_mean = round(sum(case_top3) / len(case_top3), 1) if case_top3 else 0.0
    ft_mean = round(sum(case_fault_type) / len(case_fault_type), 1) if case_fault_type else 0.0
    far_mean = round(sum(case_false_alarms) / len(case_false_alarms), 1) if case_false_alarms else 0.0
    grounded_rate = round(100.0 * valid_claims / total_claims, 1) if total_claims > 0 else 0.0

    top1_ci = bootstrap_ci_by_case(case_top1, n_bootstrap=n_bootstrap, seed=seed)
    top3_ci = bootstrap_ci_by_case(case_top3, n_bootstrap=n_bootstrap, seed=seed)

    return {
        "system": scored_records[0].get("system", "unknown"),
        "n_fault_cases": len(by_case_fault),
        "n_healthy_cases": len(by_case_healthy),
        "n_total_runs": len(scored_records),
        "top1_accuracy_pct": top1_mean,
        "top1_ci95_low": top1_ci[0],
        "top1_ci95_high": top1_ci[1],
        "top3_accuracy_pct": top3_mean,
        "top3_ci95_low": top3_ci[0],
        "top3_ci95_high": top3_ci[1],
        "fault_type_accuracy_pct": ft_mean,
        "false_alarm_rate_pct": far_mean,
        "grounded_claim_rate_pct": grounded_rate,
        "total_claims": total_claims,
        "valid_claims": valid_claims,
        "median_latency_sec": percentile(all_latencies, 50),
        "p95_latency_sec": percentile(all_latencies, 95),
        "avg_cost_usd": round(sum(all_costs) / len(all_costs), 6) if all_costs else 0.0,
    }


def export_claim_audit_sample(
    raw_records: List[Dict[str, Any]],
    evidence_maps_by_id: Dict[str, Dict[str, str]],
    out_csv: Path,
    sample_size: int = 50,
    seed: int = 42,
) -> int:
    """Export up to 50 random claims for manual human verification (PRD Section 11)."""
    pool: List[Dict[str, Any]] = []
    for rec in raw_records:
        inc_id = rec.get("incident_id", rec.get("scored", {}).get("incident_id", ""))
        sys_name = rec.get("system", "unknown")
        ev_map = evidence_maps_by_id.get(inc_id, {})
        for claim in rec.get("claims", []) or []:
            if not isinstance(claim, dict):
                continue
            ev_ids = [str(e) for e in (claim.get("evidence_ids") or [])]
            ev_text = " | ".join(ev_map.get(eid, f"MISSING:{eid}") for eid in ev_ids)
            pool.append(
                {
                    "system": sys_name,
                    "incident_id": inc_id,
                    "claim_text": str(claim.get("text", "")),
                    "evidence_ids": ",".join(ev_ids),
                    "evidence_text": ev_text,
                    "human_supported": "",  # yes / no / unsure
                    "reviewer_note": "",
                }
            )

    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:sample_size]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system",
        "incident_id",
        "claim_text",
        "evidence_ids",
        "evidence_text",
        "human_supported",
        "reviewer_note",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    return len(selected)
