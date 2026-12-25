"""Idempotent Neo4j adapter implementing PRD Section 6 + FR-02 + FR-12.

Uses lazy `neo4j` driver import so local NetworkX mode works without installing Neo4j.
Every write uses `MERGE` so running ingestion twice never creates duplicate nodes/edges.
Similar past incident search strictly filters `i.timestamp < $alert_timestamp`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from graph.build_kg import TemporalKnowledgeGraph


def _get_neo4j_driver(uri: str, user: str, password: str):
    try:
        from neo4j import GraphDatabase  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The optional 'neo4j' package is not installed. "
            "Install it with: pip install neo4j"
        ) from exc
    return GraphDatabase.driver(uri, auth=(user, password))


class Neo4jStore:
    """Persistent Neo4j writer and temporal query adapter."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        driver: Optional[Any] = None,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "")
        if driver is not None:
            self._driver = driver
        else:
            if not self.password:
                raise ValueError("NEO4J_PASSWORD environment variable is required to connect to Neo4j.")
            self._driver = _get_neo4j_driver(self.uri, self.user, self.password)

    def close(self) -> None:
        self._driver.close()

    def ensure_constraints(self) -> None:
        """Create uniqueness constraints so MERGE stays fast and duplicate-free (FR-02)."""
        statements = [
            "CREATE CONSTRAINT svc_id IF NOT EXISTS FOR (n:Service) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT dep_id IF NOT EXISTS FOR (n:Deployment) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT alert_id IF NOT EXISTS FOR (n:Alert) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT logpat_id IF NOT EXISTS FOR (n:LogPattern) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT inc_id IF NOT EXISTS FOR (n:Incident) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT rb_id IF NOT EXISTS FOR (n:Runbook) REQUIRE n.id IS UNIQUE",
        ]
        with self._driver.session() as session:
            for cypher in statements:
                session.run(cypher)

    def sync_from_kg(self, kg: TemporalKnowledgeGraph) -> Dict[str, int]:
        """Idempotently persist all nodes and edges from a TemporalKnowledgeGraph."""
        label_map = {
            "service": "Service",
            "deployment": "Deployment",
            "alert": "Alert",
            "log_pattern": "LogPattern",
            "incident": "Incident",
            "runbook": "Runbook",
        }
        nodes_written = 0
        edges_written = 0

        with self._driver.session() as session:
            for node_id, data in kg.graph.nodes(data=True):
                label = label_map.get(data.get("node_type", ""), "Entity")
                props = {k: v for k, v in data.items() if v is not None}
                props["id"] = node_id
                session.run(
                    f"MERGE (n:{label} {{id: $id}}) SET n += $props",
                    id=node_id,
                    props=props,
                )
                nodes_written += 1

            for src, dst, data in kg.graph.edges(data=True):
                edge_type = str(data.get("edge_type", "RELATED")).upper()
                valid_from = data.get("valid_from") or ""
                props = {k: v for k, v in data.items() if v is not None}
                props["valid_from"] = valid_from
                session.run(
                    f"MATCH (a {{id: $src}}), (b {{id: $dst}}) "
                    f"MERGE (a)-[r:{edge_type} {{valid_from: $valid_from}}]->(b) "
                    f"SET r += $props",
                    src=src,
                    dst=dst,
                    valid_from=valid_from,
                    props=props,
                )
                edges_written += 1

        return {"nodes_merged": nodes_written, "edges_merged": edges_written}

    def find_similar_past_incidents(
        self,
        services: List[str],
        alert_timestamp: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find past incidents affecting `services` strictly older than `alert_timestamp` (FR-12)."""
        cypher = (
            "MATCH (i:Incident)-[:AFFECTED]->(s:Service) "
            "WHERE s.name IN $services AND i.timestamp IS NOT NULL AND i.timestamp < $alert_timestamp "
            "RETURN DISTINCT i.id AS id, s.name AS service, i.timestamp AS timestamp, "
            "i.root_cause AS root_cause, i.resolution AS resolution "
            "ORDER BY i.timestamp DESC LIMIT $limit"
        )
        with self._driver.session() as session:
            records = session.run(
                cypher,
                services=services,
                alert_timestamp=alert_timestamp,
                limit=limit,
            )
            return [dict(r) for r in records]
