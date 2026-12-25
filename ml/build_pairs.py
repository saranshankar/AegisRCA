"""Build leak-free 3-class claim-evidence Verifier pairs from real RCAEval RE2+RE3 data.

Labels:
  - supported
  - not_supported          (hard negatives: wrong_service, wrong_value, wrong_fault)
  - not_enough_information (key evidence for the claimed service removed)

Split (strictly by microservice system — zero service-name leakage!):
  - train / val : Online Boutique (OB) + Sock Shop (SS)  [case-level 85% / 15% split]
  - test        : Train Ticket (TT)                      [100% unseen system]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


FAULT_DESCRIPTIONS = {
    "cpu": "CPU saturation",
    "mem": "memory exhaustion",
    "disk": "disk I/O pressure",
    "delay": "network latency delay",
    "loss": "packet loss",
    "socket": "socket/network errors",
    "f1": "application code fault F1 (return/response error)",
    "f2": "application code fault F2 (service failure)",
    "f3": "application code fault F3 (exception/latency bug)",
    "f4": "application code fault F4 (logic/request fault)",
    "f5": "application code fault F5 (code regression)",
}


def _compute_service_metric_deltas(
    df: pd.DataFrame,
    inject_ts: float,
    root_cause_service: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (root_cause_deltas, other_service_deltas) sorted by absolute z-score."""
    time_col = "time" if "time" in df.columns else "timestamp"
    if time_col not in df.columns:
        return [], []

    df_s = df.sort_values(time_col)
    pre = df_s[df_s[time_col] < inject_ts]
    post = df_s[df_s[time_col] >= inject_ts]
    if len(pre) < 3 or len(post) < 3:
        return [], []

    rc_lower = root_cause_service.lower()
    rc_items: List[Dict[str, Any]] = []
    other_items: List[Dict[str, Any]] = []

    for col in df.columns:
        if col == time_col or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        base_mean = float(pre[col].mean()) if pd.notna(pre[col].mean()) else 0.0
        post_mean = float(post[col].mean()) if pd.notna(post[col].mean()) else 0.0
        std = float(pre[col].std()) if pd.notna(pre[col].std()) else 0.0
        delta = post_mean - base_mean
        if abs(delta) < 1e-6:
            continue
        z = abs(delta) / max(std, 1e-4)
        # Split `<service>_<metric>` (RCAEval naming convention)
        if "_" in col:
            svc, metric = col.split("_", 1)
        else:
            svc, metric = "unknown", col

        entry = {
            "service": svc,
            "metric": metric,
            "baseline": round(base_mean, 3),
            "post": round(post_mean, 3),
            "delta": round(delta, 3),
            "z": round(z, 2),
            "direction": "increased" if delta > 0 else "decreased",
            "line": (
                f"[metric] {svc} {metric}: baseline={round(base_mean, 3)} "
                f"-> post={round(post_mean, 3)} ({'+' if delta >= 0 else ''}{round(delta, 3)}, z={round(z, 1)})"
            ),
        }
        if svc.lower() == rc_lower or rc_lower in svc.lower():
            rc_items.append(entry)
        else:
            other_items.append(entry)

    rc_items.sort(key=lambda x: x["z"], reverse=True)
    other_items.sort(key=lambda x: x["z"], reverse=True)
    return rc_items, other_items


def _extract_logs_for_case(
    logs_path: Path,
    inject_ts: float,
    root_cause_service: str,
    max_rc: int = 3,
    max_other: int = 3,
) -> Tuple[List[str], List[str]]:
    if not logs_path.exists():
        return [], []
    df = pd.read_parquet(logs_path)
    if df.empty or "message" not in df.columns:
        return [], []

    ts_col = "timestamp" if "timestamp" in df.columns else "time"
    svc_col = "container_name" if "container_name" in df.columns else "service"
    if ts_col not in df.columns or svc_col not in df.columns:
        return [], []

    ts = pd.to_numeric(df[ts_col], errors="coerce")
    med = ts.dropna().median() if not ts.dropna().empty else 0
    if med > 1e15:
        ts = ts / 1e9
    elif med > 1e12:
        ts = ts / 1e3

    post = df.loc[ts >= inject_ts].copy()
    if post.empty:
        return [], []

    # Prioritize error/timeout/exception keywords
    post["_err"] = post["message"].astype(str).str.contains(
        r"error|fail|timeout|exception|throttle|reset|refused|500|warn|slow|oom",
        case=False,
        regex=True,
    )
    post = post.sort_values("_err", ascending=False)

    rc_lower = root_cause_service.lower()
    rc_logs: List[str] = []
    other_logs: List[str] = []
    seen: set[str] = set()

    for _, row in post.iterrows():
        svc = str(row[svc_col])
        msg = " ".join(str(row["message"]).split())[:180]
        key = f"{svc}:{msg[:60]}"
        if key in seen:
            continue
        seen.add(key)
        line = f"[log] {svc}: {msg}"
        if (svc.lower() == rc_lower or rc_lower in svc.lower()) and len(rc_logs) < max_rc:
            rc_logs.append(line)
        elif svc.lower() != rc_lower and len(other_logs) < max_other:
            other_logs.append(line)
        if len(rc_logs) >= max_rc and len(other_logs) >= max_other:
            break

    return rc_logs, other_logs


def _pick_neighbor_service(other_items: List[Dict[str, Any]], rc_service: str, rng: random.Random) -> str:
    candidates = sorted({x["service"] for x in other_items if x["service"].lower() != rc_service.lower()})
    if candidates:
        return rng.choice(candidates)
    return "unrelated-gateway"


def _build_pairs_for_case(
    row: pd.Series,
    rcaeval_dir: Path,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    case_name = str(row["case"])
    system = str(row["system"]).lower()
    rc_service = str(row["root_cause_service"])
    fault = str(row["fault"]).lower()
    inject_ts = float(row["inject_time"])

    case_dir = rcaeval_dir / case_name
    metrics_path = case_dir / "metrics.parquet"
    logs_path = case_dir / "logs.parquet"
    if not metrics_path.exists():
        return []

    m_df = pd.read_parquet(metrics_path)
    rc_metrics, other_metrics = _compute_service_metric_deltas(m_df, inject_ts, rc_service)
    if not rc_metrics:
        return []

    rc_logs, other_logs = _extract_logs_for_case(logs_path, inject_ts, rc_service)
    top_m = rc_metrics[0]
    fault_desc = FAULT_DESCRIPTIONS.get(fault, fault)

    # Full evidence block (mix of root-cause + background telemetry for realism)
    full_lines = [m["line"] for m in rc_metrics[:3]]
    if other_metrics:
        full_lines.append(other_metrics[0]["line"])
    full_lines.extend(rc_logs[:2])
    if other_logs:
        full_lines.append(other_logs[0])
    rng.shuffle(full_lines)
    full_evidence = "\n".join(full_lines)

    # Distractor-only evidence block (key root-cause evidence removed!)
    weak_lines = [m["line"] for m in other_metrics[:3]] + other_logs[:2]
    if not weak_lines:
        return []
    weak_evidence = "\n".join(weak_lines)

    # --- 1. SUPPORTED (true value/direction claim grounded in exact evidence) ---
    sup_templates = [
        (
            f"After fault injection, {top_m['service']} {top_m['metric']} {top_m['direction']} "
            f"from {top_m['baseline']} to {top_m['post']}."
        ),
        (
            f"Telemetry shows {top_m['service']} experienced a {top_m['metric']} shift "
            f"(baseline {top_m['baseline']} to post-fault {top_m['post']})."
        ),
        (
            f"Evidence confirms {top_m['service']} {top_m['metric']} {top_m['direction']} "
            f"by {abs(top_m['delta']):.3f} relative to baseline {top_m['baseline']}."
        ),
    ]
    sup_claim = rng.choice(sup_templates)

    # --- 2. NOT_SUPPORTED (rotate hard negatives: wrong_service / wrong_direction / wrong_metric_val) ---
    wrong_svc = _pick_neighbor_service(other_metrics, rc_service, rng)
    opp_dir = "decreased" if top_m["direction"] == "increased" else "increased"
    wrong_post = round(top_m["baseline"] - top_m["delta"], 3) if abs(top_m["delta"]) > 0 else round(top_m["post"] + 50.0, 3)

    # Pick a distinct wrong fault/metric when constructing hard negatives
    other_metric_names = sorted({m["metric"] for m in other_metrics if m["metric"] != top_m["metric"]})
    wrong_metric_name = rng.choice(other_metric_names) if other_metric_names else "error_rate"

    neg_choice = rng.choice(["wrong_service", "wrong_direction", "wrong_value"])
    if neg_choice == "wrong_service":
        neg_claim = (
            f"After fault injection, {wrong_svc} {top_m['metric']} {top_m['direction']} "
            f"from {top_m['baseline']} to {top_m['post']}."
        )
    elif neg_choice == "wrong_direction":
        neg_claim = (
            f"After fault injection, {top_m['service']} {top_m['metric']} {opp_dir} "
            f"from {top_m['baseline']} to {wrong_post}."
        )
    else:
        neg_claim = (
            f"Evidence confirms {wrong_svc} triggered {wrong_metric_name} jumping "
            f"from {top_m['baseline']} to {round(top_m['post'] * 2.5 + 10.0, 3)}."
        )

    # --- 3. NOT_ENOUGH_INFORMATION (key evidence removed; SAME claim text as supported so NO phrasing shortcut!) ---
    nei_claim = sup_claim

    base_meta = {
        "case": case_name,
        "system": system,
        "fault_type": fault,
        "root_cause_service": rc_service,
    }
    pairs_out: List[Dict[str, Any]] = [
        {**base_meta, "claim": sup_claim, "evidence": full_evidence, "label": "supported", "neg_kind": "none"},
        {**base_meta, "claim": neg_claim, "evidence": full_evidence, "label": "not_supported", "neg_kind": neg_choice},
        {**base_meta, "claim": nei_claim, "evidence": weak_evidence, "label": "not_enough_information", "neg_kind": "missing_evidence"},
    ]

    # Add a second balanced triple using the 2nd anomalous metric (when present) for richer training/eval
    if len(rc_metrics) >= 2:
        m2 = rc_metrics[1]
        sup2 = (
            f"Telemetry indicates {m2['service']} {m2['metric']} {m2['direction']} "
            f"from {m2['baseline']} to {m2['post']} after injection."
        )
        wrong_svc2 = _pick_neighbor_service(other_metrics, rc_service, rng)
        opp_dir2 = "decreased" if m2["direction"] == "increased" else "increased"
        if neg_choice == "wrong_service":
            neg2 = (
                f"Telemetry indicates {m2['service']} {m2['metric']} {opp_dir2} "
                f"from {m2['baseline']} to {round(m2['baseline'] - m2['delta'], 3)} after injection."
            )
            nk2 = "wrong_direction"
        else:
            neg2 = (
                f"Telemetry indicates {wrong_svc2} {m2['metric']} {m2['direction']} "
                f"from {m2['baseline']} to {m2['post']} after injection."
            )
            nk2 = "wrong_service"
        nei2 = (
            f"Telemetry indicates {m2['service']} {m2['metric']} {m2['direction']} "
            f"from {m2['baseline']} to {m2['post']} after injection."
        )
        pairs_out.extend(
            [
                {**base_meta, "claim": sup2, "evidence": full_evidence, "label": "supported", "neg_kind": "none"},
                {**base_meta, "claim": neg2, "evidence": full_evidence, "label": "not_supported", "neg_kind": nk2},
                {**base_meta, "claim": nei2, "evidence": weak_evidence, "label": "not_enough_information", "neg_kind": "missing_evidence"},
            ]
        )

    return pairs_out


def build_splits(
    rcaeval_dir: Path,
    out_dir: Path,
    seed: int = 42,
    val_frac: float = 0.15,
    test_system: str = "tt",
) -> Dict[str, Any]:
    cases_path = rcaeval_dir / "cases.parquet"
    if not cases_path.exists():
        raise FileNotFoundError(f"Missing {cases_path}. Run ml.download_rcaeval first.")

    df = pd.read_parquet(cases_path)
    sub = df[df["suite"].isin(["RE2", "RE3"])].copy()
    rng = random.Random(seed)

    train_val_cases = sorted(sub[sub["system"].str.lower() != test_system]["case"].tolist())
    test_cases = sorted(sub[sub["system"].str.lower() == test_system]["case"].tolist())

    rng.shuffle(train_val_cases)
    n_val = max(1, int(len(train_val_cases) * val_frac))
    val_case_set = set(train_val_cases[:n_val])
    train_case_set = set(train_val_cases[n_val:])
    test_case_set = set(test_cases)

    # Safety assertions: zero overlap across splits
    assert not (train_case_set & val_case_set)
    assert not (train_case_set & test_case_set)
    assert not (val_case_set & test_case_set)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for _, row in sub.iterrows():
        c = str(row["case"])
        pairs = _build_pairs_for_case(row, rcaeval_dir, rng)
        if not pairs:
            continue
        if c in train_case_set:
            splits["train"].extend(pairs)
        elif c in val_case_set:
            splits["val"].extend(pairs)
        elif c in test_case_set:
            splits["test"].extend(pairs)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {
        "source": "phamquiluan/RCAEval (RE2 + RE3, CC BY 4.0)",
        "test_system_held_out": test_system,
        "seed": seed,
        "splits": {},
    }
    for name, items in splits.items():
        rng.shuffle(items)
        out_path = out_dir / f"{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        stats["splits"][name] = {
            "count": len(items),
            "labels": dict(Counter(x["label"] for x in items)),
            "systems": dict(Counter(x["system"] for x in items)),
            "neg_kinds": dict(Counter(x["neg_kind"] for x in items)),
        }

    with open(out_dir / "stats.json", "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free Verifier claim-evidence pairs from RCAEval.")
    parser.add_argument("--rcaeval-dir", type=Path, default=Path("data/raw/rcaeval"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/finetune"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-system", default="tt", help="System held out for testing (ob, ss, or tt)")
    args = parser.parse_args()

    stats = build_splits(args.rcaeval_dir, args.out_dir, seed=args.seed, test_system=args.test_system)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
