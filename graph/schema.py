from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class NodeType(str, Enum):
    SERVICE = "service"
    DEPLOYMENT = "deployment"
    ALERT = "alert"
    LOG_PATTERN = "log_pattern"
    INCIDENT = "incident"
    RUNBOOK = "runbook"


class EdgeType(str, Enum):
    # PRD Section 6 canonical edge types
    CALLS = "CALLS"              # Service -> Service
    CHANGED = "CHANGED"          # Deployment -> Service
    FIRED_ON = "FIRED_ON"        # Alert -> Service
    EMITS = "EMITS"              # Service -> LogPattern
    AFFECTED = "AFFECTED"        # Incident -> Service
    DOCUMENTS = "DOCUMENTS"      # Runbook -> Service


class GraphNode(BaseModel):
    id: str
    node_type: NodeType
    name: str
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    edge_type: EdgeType
    timestamp: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
