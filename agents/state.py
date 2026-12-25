from typing import Any, Dict, List, Optional, TypedDict


class RCAState(TypedDict, total=False):
    # Input (label-free incident only)
    incident: Dict[str, Any]
    alert_service: str
    alert_timestamp: str
    alert_message: str
    scope_services: List[str]

    # Parallel investigator outputs (structured items with id + text)
    log_items: List[Dict[str, Any]]
    metric_items: List[Dict[str, Any]]
    trace_items: List[Dict[str, Any]]
    deploy_items: List[Dict[str, Any]]

    # Backward-readable text lists
    log_findings: List[str]
    metric_findings: List[str]
    trace_findings: List[str]
    deploy_findings: List[str]

    # Hypothesis & verification loop
    hypothesis: Dict[str, Any]
    status: str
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
