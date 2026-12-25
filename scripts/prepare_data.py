import json
from pathlib import Path
from typing import Any, Dict, List
from config import settings


OTEL_DEMO_SERVICES = [
    "frontend",
    "checkoutservice",
    "paymentservice",
    "cartservice",
    "productcatalogservice",
    "recommendationservice",
    "currencyservice",
    "shippingservice",
    "emailservice",
    "adservice",
]

OTEL_DEMO_DEPENDENCIES = [
    ["frontend", "checkoutservice"],
    ["frontend", "productcatalogservice"],
    ["frontend", "recommendationservice"],
    ["frontend", "currencyservice"],
    ["frontend", "adservice"],
    ["checkoutservice", "paymentservice"],
    ["checkoutservice", "cartservice"],
    ["checkoutservice", "shippingservice"],
    ["checkoutservice", "emailservice"],
    ["checkoutservice", "currencyservice"],
    ["productcatalogservice", "currencyservice"],
]


def load_otel_exports(raw_dir: Path) -> List[Dict[str, Any]]:
    """Load normalized incident JSON files dropped into data/raw/otel_demo/."""
    incidents: List[Dict[str, Any]] = []
    if not raw_dir.exists():
        return incidents

    for path in sorted(raw_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("services", OTEL_DEMO_SERVICES)
        data.setdefault("dependencies", OTEL_DEMO_DEPENDENCIES)
        incidents.append(data)
    return incidents


def load_rcaeval_exports(raw_dir: Path) -> List[Dict[str, Any]]:
    """Load RCAEval-style JSON incident exports from data/raw/rcaeval/."""
    incidents: List[Dict[str, Any]] = []
    if not raw_dir.exists():
        return incidents

    for path in sorted(raw_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        incidents.append(data)
    return incidents


def load_existing_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    otel_dir = settings.RAW_DATA_DIR / "otel_demo"
    rcaeval_dir = settings.RAW_DATA_DIR / "rcaeval"

    existing = load_existing_jsonl(settings.INCIDENTS_FILE)
    existing_ids = {inc["incident_id"] for inc in existing}

    new_incidents = load_otel_exports(otel_dir) + load_rcaeval_exports(rcaeval_dir)
    added = 0
    for inc in new_incidents:
        if inc.get("incident_id") not in existing_ids:
            existing.append(inc)
            existing_ids.add(inc["incident_id"])
            added += 1

    with open(settings.INCIDENTS_FILE, "w", encoding="utf-8") as f:
        for inc in existing:
            f.write(json.dumps(inc) + "\n")

    print(
        f"Prepared {len(existing)} total incident(s) in {settings.INCIDENTS_FILE} "
        f"(+{added} new from raw exports)."
    )


if __name__ == "__main__":
    main()