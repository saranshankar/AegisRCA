"""Local JSONL step tracer for full run replay & reproducibility (FR-08, NFR-06)."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate_cost_usd(tokens: int, cost_per_1k_usd: Optional[float] = None) -> float:
    """Estimate API cost in USD (0.0 for local Ollama models by default)."""
    rate = settings.COST_PER_1K_TOKENS_USD if cost_per_1k_usd is None else cost_per_1k_usd
    return round((max(0, int(tokens)) / 1000.0) * max(0.0, float(rate)), 6)


def hash_prompt(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


class StepTracer:
    """Appends run metadata and every agent step to a JSONL file for step-by-step replay."""

    def __init__(
        self,
        incident_id: str,
        system: str,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        prompt_hashes: Optional[Dict[str, str]] = None,
        traces_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
    ) -> None:
        self.run_id = run_id or f"{incident_id}-{system}-{uuid.uuid4().hex[:8]}"
        self.incident_id = incident_id
        self.system = system
        self.model_name = model_name or settings.MODEL_NAME
        self.temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
        self.traces_dir = Path(traces_dir or settings.TRACES_DIR)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.traces_dir / f"{self.run_id}.jsonl"
        self.step_index = 0

        self._append(
            {
                "type": "run_metadata",
                "run_id": self.run_id,
                "incident_id": self.incident_id,
                "system": self.system,
                "model_name": self.model_name,
                "embedding_model": settings.EMBEDDING_MODEL,
                "temperature": self.temperature,
                "max_retries": settings.MAX_VERIFY_RETRIES,
                "max_tool_calls": settings.MAX_TOOL_CALLS,
                "max_tokens": settings.MAX_TOKENS_PER_RUN,
                "max_duration_s": settings.MAX_DURATION_S,
                "prompt_hashes": prompt_hashes or {},
                "started_at": utc_now_iso(),
            }
        )

    def _append(self, record: Dict[str, Any]) -> None:
        with open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def log_step(
        self,
        step_name: str,
        step_input: Any,
        step_output: Any,
        duration_s: float,
        tokens: int = 0,
        cost_usd: Optional[float] = None,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> None:
        self.step_index += 1
        actual_cost = estimate_cost_usd(tokens) if cost_usd is None else round(float(cost_usd), 6)
        self._append(
            {
                "type": "step",
                "step_index": self.step_index,
                "run_id": self.run_id,
                "step_name": step_name,
                "input": step_input,
                "output": step_output,
                "duration_s": round(max(0.0, float(duration_s)), 4),
                "tokens": int(tokens),
                "cost_usd": actual_cost,
                "status": status,
                "error": error,
                "timestamp": utc_now_iso(),
            }
        )

    def finalize(self, report: Dict[str, Any], budget_snapshot: Optional[Dict[str, Any]] = None) -> None:
        self._append(
            {
                "type": "run_summary",
                "run_id": self.run_id,
                "incident_id": self.incident_id,
                "finished_at": utc_now_iso(),
                "total_steps": self.step_index,
                "report": report,
                "budget": budget_snapshot or {},
            }
        )


def load_trace(trace_path: Path) -> List[Dict[str, Any]]:
    """Load all records (metadata, steps, summary) from a trace JSONL file."""
    records: List[Dict[str, Any]] = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
