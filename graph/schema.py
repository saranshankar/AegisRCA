from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class NodeType(str, Enum):
    SERVICE = "service"
    DEPLOYMENT = "deployment"
    ALERT = "alert"
    INCIDENT = "incident"


class EdgeType(str, Enum):
    CALLS = "CALLS"                   # Service -> Service dependency
    DEPLOYED_TO = "DEPLOYED_TO"       # Deployment -> Service
    TRIGGERED_ON = "TRIGGERED_ON"     # Alert -> Service
    AFFECTED = "AFFECTED"             # Incident -> Service
    CAUSED_BY = "CAUSED_BY"           # Incident -> Deployment / Service


class GraphNode(BaseModel):
    id: str
    node_type: NodeType
    name: str
    timestamp: Optional[str] = None   # ISO-8601 UTC timestamp for temporal nodes
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    edge_type: EdgeType
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)