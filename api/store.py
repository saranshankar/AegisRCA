"""Local JSON store for FastAPI incident reports and human approval state."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from rag.evidence import strip_ground_truth


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class IncidentStore:
    """Persists investigation records and human approvals under `results/api_runs/`."""

    def __init__(self, store_dir: Optional[Path] = None) -> None:
        self.store_dir = Path(store_dir or (settings.RESULTS_DIR / "api_runs"))
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, incident_id: str) -> Path:
        safe = "".join(c for c in incident_id if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError(f"Invalid incident_id: {incident_id}")
        return self.store_dir / f"{safe}.json"

    def save_run(
        self,
        incident_id: str,
        report: Dict[str, Any],
        evidence_map: Dict[str, str],
        trace_path: Optional[str] = None,
        run_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "incident_id": incident_id,
            "run_id": run_id,
            "report": report,
            "evidence_map": evidence_map,
            "trace_path": trace_path,
            "approval": {
                "decision": "pending",
                "reviewer": None,
                "note": None,
                "decided_at": None,
                "auto_executed": False,
            },
            "meta": extra or {},
            "created_at": _utc_now(),
        }
        with open(self._path(incident_id), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        return record

    def get(self, incident_id: str) -> Optional[Dict[str, Any]]:
        path = self._path(incident_id)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_runs(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for path in sorted(self.store_dir.glob("*.json")):
            with open(path, "r", encoding="utf-8") as f:
                records.append(json.load(f))
        return records

    def set_approval(
        self,
        incident_id: str,
        decision: str,
        reviewer: str = "anonymous",
        note: str = "",
    ) -> Optional[Dict[str, Any]]:
        record = self.get(incident_id)
        if record is None:
            return None

        record["approval"] = {
            "decision": decision,
            "reviewer": reviewer or "anonymous",
            "note": note,
            "decided_at": _utc_now(),
            # Safety guarantee (FR-11): nothing ever runs automatically
            "auto_executed": False,
        }
        with open(self._path(incident_id), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        return record


def load_available_cases(include_dev_split: bool = True) -> Dict[str, Dict[str, Any]]:
    """Load label-free cases available for investigation (never returns ground_truth)."""
    candidates: List[Path] = []
    if settings.INCIDENTS_FILE.exists():
        candidates.append(settings.INCIDENTS_FILE)
    if include_dev_split:
        dev_path = settings.PROCESSED_DIR / "dev_cases.jsonl"
        if dev_path.exists():
            candidates.append(dev_path)

    cases: Dict[str, Dict[str, Any]] = {}
    for path in candidates:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                inc = strip_ground_truth(json.loads(line))
                cases[inc["incident_id"]] = inc
    return cases
