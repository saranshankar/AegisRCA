from typing import Any, Dict, List, Optional, TypedDict


class RCAState(TypedDict, total=False):
    # Input
    incident: Dict[str, Any]
    alert_service: str
    alert_timestamp: str
    alert_message: str
    scope_services: List[str]

    # Parallel investigator outputs
    log_findings: List[str]
    metric_findings: List[str]
    trace_findings: List[str]
    deploy_findings: List[str]

    # Hypothesis & verification loop
    hypothesis: Dict[str, Any]
    verified: bool
    verification_feedback: str
    retry_count: int
    max_retries: int

    # Human-in-the-loop gate
    human_approved: Optional[bool]
    proposed_action: str
    execution_status: str

    # Telemetry
    total_tokens: int
    latency_sec: float