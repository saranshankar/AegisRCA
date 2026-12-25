import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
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


def split_incident_and_label(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    """Ensure ground_truth is stored separately and never remains inside incident data."""
    incident = {k: v for k, v in raw.items() if k != "ground_truth"}
    if "ground_truth" in raw:
        label = {
            "incident_id": raw["incident_id"],
            "ground_truth": raw["ground_truth"],
        }
        return incident, label
    return incident, None


def main() -> None:
    otel_dir = settings.RAW_DATA_DIR / "otel_demo"
    rcaeval_dir = settings.RAW_DATA_DIR / "rcaeval"

    existing_incidents = [
        {k: v for k, v in inc.items() if k != "ground_truth"}
        for inc in load_existing_jsonl(settings.INCIDENTS_FILE)
    ]
    existing_ids = {inc["incident_id"] for inc in existing_incidents}

    existing_labels = load_existing_jsonl(settings.LABELS_FILE)
    label_ids = {lbl["incident_id"] for lbl in existing_labels}

    new_raw = load_otel_exports(otel_dir) + load_rcaeval_exports(rcaeval_dir)
    added = 0
    for raw in new_raw:
        incident, label = split_incident_and_label(raw)
        inc_id = incident.get("incident_id")
        if inc_id not in existing_ids:
            existing_incidents.append(incident)
            existing_ids.add(inc_id)
            added += 1
        if label is not None and inc_id not in label_ids:
            existing_labels.append(label)
            label_ids.add(inc_id)

    with open(settings.INCIDENTS_FILE, "w", encoding="utf-8") as f:
        for inc in existing_incidents:
            f.write(json.dumps(inc) + "\n")

    with open(settings.LABELS_FILE, "w", encoding="utf-8") as f:
        for lbl in existing_labels:
            f.write(json.dumps(lbl) + "\n")

    print(
        f"Prepared {len(existing_incidents)} incident(s) in {settings.INCIDENTS_FILE} "
        f"and {len(existing_labels)} label(s) in {settings.LABELS_FILE} "
        f"(+{added} new from raw exports)."
    )


if __name__ == "__main__":
    main()
