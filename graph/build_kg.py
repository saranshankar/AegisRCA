"""Idempotent Temporal Knowledge Graph implementing PRD Section 6 (FR-02).

Guarantees:
- Running ingestion twice yields the EXACT same node and edge counts.
- Changing edges store `valid_from` and `valid_to` properties.
- Includes all 6 PRD node types: Service, Deployment, Alert, LogPattern, Incident, Runbook.
- Includes all 6 PRD edge types: CALLS, CHANGED, FIRED_ON, EMITS, AFFECTED, DOCUMENTS.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional
import networkx as nx
from graph.schema import EdgeType, GraphEdge, GraphNode, NodeType


def extract_log_template(message: str) -> str:
    """Normalize variable numbers, UUIDs, IPs, and quoted values into a stable template."""
    tmpl = str(message)
    tmpl = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "<UUID>", tmpl, flags=re.I)
    tmpl = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", tmpl)
    tmpl = re.sub(r"\b\d+(?:\.\d+)?\b", "<NUM>", tmpl)
    return " ".join(tmpl.split())


class TemporalKnowledgeGraph:
    """Idempotent in-memory temporal knowledge graph for microservice RCA."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_node(self, node: GraphNode) -> None:
        # NetworkX updates existing node attributes in place -> idempotent
        self.graph.add_node(
            node.id,
            node_type=node.node_type.value,
            name=node.name,
            timestamp=node.timestamp,
            **node.metadata,
        )

    def add_edge(self, edge: GraphEdge) -> None:
        # Deterministic key prevents duplicate edges when ingesting twice (FR-02)
        edge_key = f"{edge.edge_type.value}:{edge.source}->{edge.target}:{edge.valid_from or edge.timestamp or ''}"
        self.graph.add_edge(
            edge.source,
            edge.target,
            key=edge_key,
            edge_type=edge.edge_type.value,
            timestamp=edge.timestamp,
            valid_from=edge.valid_from or edge.timestamp,
            valid_to=edge.valid_to,
            **edge.metadata,
        )

    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def load_topology(
        self,
        services: List[str],
        dependencies: List[tuple[str, str]],
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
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
                    valid_from=valid_from,
                    valid_to=valid_to,
                )
            )

    def add_deployment(
        self,
        deploy_id: str,
        service: str,
        timestamp: str,
        version: str,
        change_summary: str = "",
        valid_to: Optional[str] = None,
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
                edge_type=EdgeType.CHANGED,
                timestamp=timestamp,
                valid_from=timestamp,
                valid_to=valid_to,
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
                edge_type=EdgeType.FIRED_ON,
                timestamp=timestamp,
                valid_from=timestamp,
            )
        )

    def add_log_pattern(
        self,
        service: str,
        message: str,
        level: str,
        timestamp: str,
    ) -> str:
        template = extract_log_template(message)
        sig = hashlib.sha1(f"{service}|{level.upper()}|{template}".encode("utf-8")).hexdigest()[:10]
        node_id = f"logpat:{sig}"

        if node_id in self.graph:
            existing = self.graph.nodes[node_id]
            count = int(existing.get("count", 1))
            first_seen = existing.get("first_seen") or timestamp
            # Keep idempotent attributes without changing node count
            self.graph.nodes[node_id]["count"] = count
            self.graph.nodes[node_id]["first_seen"] = min(first_seen, timestamp)
        else:
            self.add_node(
                GraphNode(
                    id=node_id,
                    node_type=NodeType.LOG_PATTERN,
                    name=template[:80],
                    timestamp=timestamp,
                    metadata={
                        "service": service,
                        "template": template,
                        "level": level.upper(),
                        "count": 1,
                        "first_seen": timestamp,
                    },
                )
            )

        self.add_edge(
            GraphEdge(
                source=f"svc:{service}",
                target=node_id,
                edge_type=EdgeType.EMITS,
                timestamp=timestamp,
                valid_from=timestamp,
            )
        )
        return node_id

    def add_runbook(
        self,
        runbook_id: str,
        title: str,
        section: str = "general",
        services: Optional[List[str]] = None,
        valid_from: Optional[str] = None,
    ) -> None:
        node_id = f"runbook:{runbook_id}"
        self.add_node(
            GraphNode(
                id=node_id,
                node_type=NodeType.RUNBOOK,
                name=title,
                metadata={
                    "title": title,
                    "section": section,
                    "text_id": runbook_id,
                },
            )
        )
        for svc in services or []:
            self.add_edge(
                GraphEdge(
                    source=node_id,
                    target=f"svc:{svc}",
                    edge_type=EdgeType.DOCUMENTS,
                    valid_from=valid_from,
                )
            )

    def add_past_incident(
        self,
        incident_id: str,
        service: str,
        timestamp: str,
        root_cause: str,
        resolution: str,
        end_timestamp: Optional[str] = None,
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
                    "start": timestamp,
                    "end": end_timestamp,
                    "confirmed_cause": root_cause,
                },
            )
        )
        self.add_edge(
            GraphEdge(
                source=node_id,
                target=f"svc:{service}",
                edge_type=EdgeType.AFFECTED,
                timestamp=timestamp,
                valid_from=timestamp,
                valid_to=end_timestamp,
            )
        )

    def ingest_incident(self, incident: Dict[str, Any], runbooks: Optional[List[Dict[str, Any]]] = None) -> None:
        """Idempotently ingest an incident dict (and optional runbooks) into this KG."""
        alert = incident.get("alert", {})
        alert_ts = alert.get("timestamp")

        self.load_topology(
            services=incident.get("services", []),
            dependencies=[tuple(d) for d in incident.get("dependencies", [])],
        )

        for dep in incident.get("deployments", []):
            self.add_deployment(
                deploy_id=dep["id"],
                service=dep["service"],
                timestamp=dep["timestamp"],
                version=dep.get("version", "unknown"),
                change_summary=dep.get("change_summary", ""),
                valid_to=dep.get("valid_to"),
            )

        if alert:
            self.add_alert(
                alert_id=alert.get("id", incident["incident_id"]),
                service=alert["service"],
                timestamp=alert["timestamp"],
                message=alert["message"],
                severity=alert.get("severity", "critical"),
            )

        for log in incident.get("logs", []):
            self.add_log_pattern(
                service=log.get("service", "unknown"),
                message=log.get("message", ""),
                level=log.get("level", "INFO"),
                timestamp=log.get("timestamp", alert_ts or ""),
            )

        for past in incident.get("past_incidents", []):
            self.add_past_incident(
                incident_id=past["id"],
                service=past["service"],
                timestamp=past["timestamp"],
                root_cause=past["root_cause"],
                resolution=past["resolution"],
                end_timestamp=past.get("end"),
            )

        for rb in runbooks or []:
            self.add_runbook(
                runbook_id=str(rb.get("id", "rb")),
                title=str(rb.get("title", "")),
                section=str(rb.get("section", "general")),
                services=incident.get("services", []) if rb.get("service") == "general" else [rb["service"]],
            )


def build_kg_from_incident(
    incident: Dict[str, Any],
    runbooks: Optional[List[Dict[str, Any]]] = None,
) -> TemporalKnowledgeGraph:
    """Build an idempotent temporal KG instance from a normalized incident dict."""
    kg = TemporalKnowledgeGraph()
    kg.ingest_incident(incident, runbooks=runbooks)
    return kg
