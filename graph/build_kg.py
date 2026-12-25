from typing import Any, Dict, List
import networkx as nx
from graph.schema import EdgeType, GraphEdge, GraphNode, NodeType


class TemporalKnowledgeGraph:
    """In-memory temporal knowledge graph for microservice RCA."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_node(self, node: GraphNode) -> None:
        self.graph.add_node(
            node.id,
            node_type=node.node_type.value,
            name=node.name,
            timestamp=node.timestamp,
            **node.metadata,
        )

    def add_edge(self, edge: GraphEdge) -> None:
        self.graph.add_edge(
            edge.source,
            edge.target,
            edge_type=edge.edge_type.value,
            timestamp=edge.timestamp,
            **edge.metadata,
        )

    def load_topology(
        self,
        services: List[str],
        dependencies: List[tuple[str, str]],
    ) -> None:
        for svc in services:
            self.add_node(
                GraphNode(
                    id=f"svc:{svc}",
                    node_type=NodeType.SERVICE,
                    name=svc,
                )
            )
        for src, dst in dependencies:
            self.add_edge(
                GraphEdge(
                    source=f"svc:{src}",
                    target=f"svc:{dst}",
                    edge_type=EdgeType.CALLS,
                )
            )

    def add_deployment(
        self,
        deploy_id: str,
        service: str,
        timestamp: str,
        version: str,
        change_summary: str = "",
    ) -> None:
        node_id = f"deploy:{deploy_id}"
        self.add_node(
            GraphNode(
                id=node_id,
                node_type=NodeType.DEPLOYMENT,
                name=f"{service}@{version}",
                timestamp=timestamp,
                metadata={
                    "service": service,
                    "version": version,
                    "change_summary": change_summary,
                },
            )
        )
        self.add_edge(
            GraphEdge(
                source=node_id,
                target=f"svc:{service}",
                edge_type=EdgeType.DEPLOYED_TO,
                timestamp=timestamp,
            )
        )

    def add_alert(
        self,
        alert_id: str,
        service: str,
        timestamp: str,
        message: str,
        severity: str = "critical",
    ) -> None:
        node_id = f"alert:{alert_id}"
        self.add_node(
            GraphNode(
                id=node_id,
                node_type=NodeType.ALERT,
                name=alert_id,
                timestamp=timestamp,
                metadata={
                    "service": service,
                    "message": message,
                    "severity": severity,
                },
            )
        )
        self.add_edge(
            GraphEdge(
                source=node_id,
                target=f"svc:{service}",
                edge_type=EdgeType.TRIGGERED_ON,
                timestamp=timestamp,
            )
        )

    def add_past_incident(
        self,
        incident_id: str,
        service: str,
        timestamp: str,
        root_cause: str,
        resolution: str,
    ) -> None:
        node_id = f"incident:{incident_id}"
        self.add_node(
            GraphNode(
                id=node_id,
                node_type=NodeType.INCIDENT,
                name=incident_id,
                timestamp=timestamp,
                metadata={
                    "service": service,
                    "root_cause": root_cause,
                    "resolution": resolution,
                },
            )
        )
        self.add_edge(
            GraphEdge(
                source=node_id,
                target=f"svc:{service}",
                edge_type=EdgeType.AFFECTED,
                timestamp=timestamp,
            )
        )


def build_kg_from_incident(incident: Dict[str, Any]) -> TemporalKnowledgeGraph:
    """Build a temporal KG instance from a normalized incident dict."""
    kg = TemporalKnowledgeGraph()
    kg.load_topology(
        services=incident.get("services", []),
        dependencies=[tuple(d) for d in incident.get("dependencies", [])],
    )

    for dep in incident.get("deployments", []):
        kg.add_deployment(
            deploy_id=dep["id"],
            service=dep["service"],
            timestamp=dep["timestamp"],
            version=dep.get("version", "unknown"),
            change_summary=dep.get("change_summary", ""),
        )

    if "alert" in incident:
        alert = incident["alert"]
        kg.add_alert(
            alert_id=alert.get("id", incident["incident_id"]),
            service=alert["service"],
            timestamp=alert["timestamp"],
            message=alert["message"],
            severity=alert.get("severity", "critical"),
        )

    for past in incident.get("past_incidents", []):
        kg.add_past_incident(
            incident_id=past["id"],
            service=past["service"],
            timestamp=past["timestamp"],
            root_cause=past["root_cause"],
            resolution=past["resolution"],
        )

    return kg