"""FastAPI service for IncidentGraph (PRD Section 12, FR-05, FR-08, FR-11).

Endpoints:
- GET  /health
- GET  /cases
- POST /incidents
- GET  /incidents/{incident_id}
- GET  /incidents/{incident_id}/steps
- POST /incidents/{incident_id}/approval
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agents.workflow import run_multi_agent
from api.store import IncidentStore, load_available_cases
from config import settings
from core.schemas import IncidentReport
from core.tracing import load_trace
from rag.evidence import collect_valid_evidence_map, strip_ground_truth


class IncidentSubmitRequest(BaseModel):
    incident_id: Optional[str] = None
    incident: Optional[Dict[str, Any]] = None


class ApprovalRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer: str = Field(default="on-call-engineer", min_length=1)
    note: str = Field(default="")


def create_app(
    store: Optional[IncidentStore] = None,
    runner: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    traces_dir: Optional[Path] = None,
) -> FastAPI:
    app = FastAPI(
        title="IncidentGraph API",
        version="1.1.0",
        description="Multi-agent GraphRAG root-cause analysis API with strict evidence verification.",
    )
    app.state.store = store or IncidentStore()
    app.state.runner = runner or (lambda inc: run_multi_agent(inc, human_approved=None, traces_dir=traces_dir))

    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "service": "AegisRCA API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "cases": "/cases",
        }

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_name": settings.MODEL_NAME,
            "embedding_model": settings.EMBEDDING_MODEL,
        }

    @app.get("/cases")
    def list_cases() -> Dict[str, Any]:
        cases = load_available_cases()
        items = [
            {
                "incident_id": cid,
                "alert_service": c.get("alert", {}).get("service", "unknown"),
                "alert_message": c.get("alert", {}).get("message", ""),
                "timestamp": c.get("alert", {}).get("timestamp", ""),
                "n_logs": len(c.get("logs", [])),
                "n_metrics": len(c.get("metrics", [])),
                "n_traces": len(c.get("traces", [])),
                "n_deployments": len(c.get("deployments", [])),
            }
            for cid, c in sorted(cases.items())
        ]
        return {"cases": items, "count": len(items)}

    @app.post("/incidents", response_model=IncidentReport)
    def submit_incident(payload: IncidentSubmitRequest) -> Dict[str, Any]:
        if payload.incident is not None:
            raw_inc = strip_ground_truth(payload.incident)
            if "incident_id" not in raw_inc:
                raise HTTPException(status_code=422, detail="incident payload must include 'incident_id'")
            if "alert" not in raw_inc:
                raise HTTPException(status_code=422, detail="incident payload must include 'alert'")
        elif payload.incident_id:
            cases = load_available_cases()
            if payload.incident_id not in cases:
                raise HTTPException(status_code=404, detail=f"Case '{payload.incident_id}' not found")
            raw_inc = strip_ground_truth(cases[payload.incident_id])
        else:
            raise HTTPException(status_code=422, detail="Provide either 'incident_id' or full 'incident' payload")

        inc_id = raw_inc["incident_id"]
        evidence_map = collect_valid_evidence_map(raw_inc)

        try:
            result = app.state.runner(raw_inc)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Investigation failed: {exc}") from exc

        prd_report = result.get("prd_report")
        if prd_report is None:
            prd_report = {
                "incident_id": inc_id,
                "status": result.get("status", "insufficient_evidence"),
                "causes": result.get("causes", []),
                "suggested_action": result.get("suggested_action", "Manual investigation required."),
                "cost_usd": float(result.get("cost_usd", 0.0)),
                "duration_s": float(result.get("duration_s", result.get("latency_sec", 0.0))),
            }

        validated = IncidentReport.model_validate(prd_report).to_prd_dict()
        app.state.store.save_run(
            incident_id=inc_id,
            report=validated,
            evidence_map=evidence_map,
            trace_path=result.get("trace_path"),
            run_id=result.get("run_id"),
            extra={
                "verified": result.get("verified", False),
                "retries_used": result.get("retries_used", 0),
                "verification_feedback": result.get("verification_feedback", ""),
                "model_name": result.get("model_name", settings.MODEL_NAME),
                "temperature": result.get("temperature", settings.LLM_TEMPERATURE),
            },
        )
        return validated

    @app.get("/incidents/{incident_id}")
    def get_incident(incident_id: str) -> Dict[str, Any]:
        record = app.state.store.get(incident_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Incident run '{incident_id}' not found")
        return {
            "incident_id": record["incident_id"],
            "status": record["report"]["status"],
            "report": record["report"],
            "evidence_map": record.get("evidence_map", {}),
            "approval": record.get("approval", {}),
            "meta": record.get("meta", {}),
            "run_id": record.get("run_id"),
            "created_at": record.get("created_at"),
        }

    @app.get("/incidents/{incident_id}/steps")
    def get_incident_steps(incident_id: str) -> Dict[str, Any]:
        record = app.state.store.get(incident_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Incident run '{incident_id}' not found")

        trace_path_str = record.get("trace_path")
        if not trace_path_str or not Path(trace_path_str).exists():
            return {
                "incident_id": incident_id,
                "run_id": record.get("run_id"),
                "metadata": None,
                "steps": [],
                "summary": None,
                "message": "No step trace file recorded for this run.",
            }

        records = load_trace(Path(trace_path_str))
        metadata = next((r for r in records if r.get("type") == "run_metadata"), None)
        steps = [r for r in records if r.get("type") == "step"]
        summary = next((r for r in records if r.get("type") == "run_summary"), None)
        return {
            "incident_id": incident_id,
            "run_id": record.get("run_id"),
            "metadata": metadata,
            "steps": steps,
            "summary": summary,
        }

    @app.post("/incidents/{incident_id}/approval")
    def submit_approval(incident_id: str, payload: ApprovalRequest) -> Dict[str, Any]:
        record = app.state.store.set_approval(
            incident_id=incident_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            note=payload.note,
        )
        if record is None:
            raise HTTPException(status_code=404, detail=f"Incident run '{incident_id}' not found")

        action = record["report"].get("suggested_action", "")
        return {
            "incident_id": incident_id,
            "decision": payload.decision,
            "reviewer": record["approval"]["reviewer"],
            "note": record["approval"]["note"],
            "decided_at": record["approval"]["decided_at"],
            "auto_executed": False,
            "execution_status": (
                f"APPROVED (manual execution only — nothing runs automatically): {action}"
                if payload.decision == "approved"
                else f"REJECTED (blocked): {action}"
            ),
        }

    return app


app = create_app()
