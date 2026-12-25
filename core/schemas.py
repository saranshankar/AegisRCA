"""Pydantic schemas matching the IncidentGraph PRD shared report JSON format."""

from __future__ import annotations

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field, field_validator


ReportStatus = Literal["diagnosed", "insufficient_evidence", "healthy"]


class Claim(BaseModel):
    text: str = Field(..., min_length=1)
    evidence_ids: List[str] = Field(..., min_length=1)

    @field_validator("evidence_ids")
    @classmethod
    def no_blank_ids(cls, value: List[str]) -> List[str]:
        cleaned = [str(v).strip() for v in value if str(v).strip()]
        if not cleaned:
            raise ValueError("evidence_ids must contain at least one non-empty ID")
        return cleaned


class RootCause(BaseModel):
    rank: int = Field(..., ge=1, le=3)
    service: str = Field(..., min_length=1)
    fault_type: str = Field(default="unknown", min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    claims: List[Claim] = Field(default_factory=list)


class IncidentReport(BaseModel):
    """Exact PRD report schema (FR-05, shared JSON format)."""

    incident_id: str = Field(..., min_length=1)
    status: ReportStatus
    causes: List[RootCause] = Field(default_factory=list)
    suggested_action: str = Field(default="Manual investigation required.")
    cost_usd: float = Field(default=0.0, ge=0.0)
    duration_s: float = Field(default=0.0, ge=0.0)

    def to_prd_dict(self) -> Dict[str, Any]:
        """Serialize strictly to the 6 PRD report keys."""
        return self.model_dump()


def build_prd_report(
    incident_id: str,
    status: ReportStatus,
    causes: List[Dict[str, Any]],
    suggested_action: str,
    cost_usd: float,
    duration_s: float,
) -> IncidentReport:
    """Validate and construct a schema-compliant IncidentReport."""
    validated_causes: List[RootCause] = []
    if status == "diagnosed":
        for idx, cause in enumerate(causes[:3], start=1):
            claims = []
            for c in cause.get("claims", []) or []:
                if isinstance(c, dict) and c.get("text") and c.get("evidence_ids"):
                    claims.append(Claim(text=str(c["text"]), evidence_ids=list(c["evidence_ids"])))
            conf = float(cause.get("confidence", 0.5))
            conf = max(0.0, min(1.0, conf))
            validated_causes.append(
                RootCause(
                    rank=int(cause.get("rank", idx)),
                    service=str(cause.get("service", "unknown")).strip() or "unknown",
                    fault_type=str(cause.get("fault_type", "unknown")).strip() or "unknown",
                    confidence=round(conf, 4),
                    claims=claims,
                )
            )
    return IncidentReport(
        incident_id=incident_id,
        status=status,
        causes=validated_causes,
        suggested_action=suggested_action or "Manual investigation required.",
        cost_usd=round(max(0.0, float(cost_usd)), 6),
        duration_s=round(max(0.0, float(duration_s)), 3),
    )
