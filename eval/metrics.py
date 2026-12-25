import re
from typing import Any, Dict, List


def _normalize_text(text: str) -> str:
    """Lowercase, strip bracketed prefixes like [DEPLOY ...] or [2026-...], and collapse whitespace."""
    cleaned = re.sub(r"\[[^\]]*\]", " ", str(text).lower())
    cleaned = re.sub(r"[^a-z0-9@._:-]+", " ", cleaned)
    return " ".join(cleaned.split())


def _extract_tokens(text: str) -> set[str]:
    """Extract meaningful tokens (length >= 4) for overlap matching."""
    return {t for t in _normalize_text(text).split() if len(t) >= 4}


def score_prediction(incident: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single prediction against ground truth and actual incident evidence."""
    gt = incident["ground_truth"]
    true_svc = gt["root_cause_service"].strip().lower()

    pred_svc = str(pred.get("root_cause_service", "")).strip().lower()
    top3 = [str(s).strip().lower() for s in pred.get("top_3_services", [])]

    top1_hit = 1 if pred_svc == true_svc else 0
    top3_hit = 1 if (true_svc in top3 or top1_hit == 1) else 0

    # Pool all raw evidence including timestamps, services, IDs, versions, and resolutions
    raw_evidence_parts: List[str] = []
    for log in incident.get("logs", []):
        raw_evidence_parts.append(
            f"{log.get('timestamp', '')} {log.get('service', '')} "
            f"{log.get('level', '')} {log.get('message', '')}"
        )
    for dep in incident.get("deployments", []):
        raw_evidence_parts.append(
            f"{dep.get('timestamp', '')} {dep.get('service', '')} "
            f"{dep.get('version', '')} {dep.get('id', '')} {dep.get('change_summary', '')}"
        )
    for past in incident.get("past_incidents", []):
        raw_evidence_parts.append(
            f"{past.get('timestamp', '')} {past.get('service', '')} "
            f"{past.get('root_cause', '')} {past.get('resolution', '')}"
        )
    for m in incident.get("metrics", []):
        raw_evidence_parts.append(
            f"{m.get('timestamp', '')} {m.get('service', '')} "
            f"{m.get('metric', '')} {m.get('value', '')} {m.get('baseline', '')}"
        )
    for t in incident.get("traces", []):
        raw_evidence_parts.append(
            f"{t.get('trace_id', '')} {t.get('span', '')} "
            f"{t.get('duration_ms', '')} {t.get('status', '')}"
        )

    raw_blob_full = " ".join(raw_evidence_parts).lower()
    raw_blob_norm = _normalize_text(raw_blob_full)
    raw_tokens = _extract_tokens(raw_blob_full)

    cited = pred.get("evidence", [])
    if not cited:
        faithfulness = 0.0
    else:
        grounded = 0
        for item in cited:
            raw_snippet = str(item).strip().lower()
            norm_snippet = _normalize_text(raw_snippet)
            if not norm_snippet:
                continue

            # 1. Exact substring match (raw or normalized without [timestamp] prefix)
            if raw_snippet in raw_blob_full or norm_snippet[:30] in raw_blob_norm:
                grounded += 1
                continue

            # 2. Token overlap fallback (>= 50% of meaningful tokens present)
            snippet_tokens = _extract_tokens(raw_snippet)
            if snippet_tokens:
                overlap = len(snippet_tokens & raw_tokens) / len(snippet_tokens)
                if overlap >= 0.5:
                    grounded += 1

        faithfulness = round(grounded / len(cited), 3)

    return {
        "incident_id": incident["incident_id"],
        "system": pred.get("system", "unknown"),
        "true_service": true_svc,
        "pred_service": pred_svc,
        "top1_hit": top1_hit,
        "top3_hit": top3_hit,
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