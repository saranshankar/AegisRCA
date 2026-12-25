from typing import Any, Dict, List
from rag.baseline_llm import extract_cited_ids
from rag.evidence import collect_valid_evidence_map


def score_prediction(
    incident: Dict[str, Any],
    label: Dict[str, Any],
    pred: Dict[str, Any],
) -> Dict[str, Any]:
    """Score one prediction against a separate ground-truth label and valid evidence IDs."""
    gt = label["ground_truth"]
    true_svc = str(gt["root_cause_service"]).strip().lower()

    pred_svc = str(pred.get("root_cause_service", "")).strip().lower()
    top3 = [str(s).strip().lower() for s in pred.get("top_3_services", [])]

    top1_hit = 1 if pred_svc == true_svc else 0
    top3_hit = 1 if (true_svc in top3 or top1_hit == 1) else 0

    valid_map = collect_valid_evidence_map(incident)
    valid_ids = set(valid_map.keys())

    claims = pred.get("claims", [])
    if isinstance(claims, list) and claims:
        total_claims = len(claims)
        valid_claims = 0
        cited_ids: List[str] = []
        valid_cited = 0

        for claim in claims:
            if not isinstance(claim, dict):
                continue
            ev_ids = [str(e).strip() for e in (claim.get("evidence_ids") or []) if str(e).strip()]
            cited_ids.extend(ev_ids)
            if ev_ids and all(eid in valid_ids for eid in ev_ids):
                valid_claims += 1
            valid_cited += sum(1 for eid in ev_ids if eid in valid_ids)

        faithfulness = round(valid_claims / total_claims, 3)
        cited_count = len(cited_ids)
    else:
        # No structured claims with evidence_ids -> fail closed (0.0)
        cited_ids = extract_cited_ids(pred)
        total_claims = 0
        valid_claims = 0
        cited_count = len(cited_ids)
        valid_cited = sum(1 for eid in cited_ids if eid in valid_ids)
        faithfulness = 0.0

    return {
        "incident_id": incident["incident_id"],
        "system": pred.get("system", "unknown"),
        "status": pred.get("status", "diagnosed"),
        "true_service": true_svc,
        "pred_service": pred_svc,
        "top1_hit": top1_hit,
        "top3_hit": top3_hit,
        "total_claims": total_claims,
        "valid_claims": valid_claims,
        "cited_id_count": cited_count,
        "valid_id_count": valid_cited,
        "faithfulness": faithfulness,
        "latency_sec": float(pred.get("latency_sec", 0.0)),
        "approx_tokens": int(pred.get("approx_tokens", 0)),
    }


def aggregate_scores(scored_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-incident scores into summary metrics for one system."""
    n = len(scored_rows)
    if n == 0:
        return {}
    return {
        "system": scored_rows[0]["system"],
        "n_incidents": n,
        "top1_accuracy_pct": round(100 * sum(r["top1_hit"] for r in scored_rows) / n, 1),
        "top3_accuracy_pct": round(100 * sum(r["top3_hit"] for r in scored_rows) / n, 1),
        "evidence_faithfulness_pct": round(100 * sum(r["faithfulness"] for r in scored_rows) / n, 1),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in scored_rows) / n, 2),
        "avg_tokens": round(sum(r["approx_tokens"] for r in scored_rows) / n, 1),
    }
