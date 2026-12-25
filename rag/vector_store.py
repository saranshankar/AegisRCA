from typing import Any, Dict, List, Optional
import chromadb
from config import settings


class VectorStore:
    """Local ChromaDB wrapper for logs, runbooks, and past incident reports."""

    def __init__(self, collection_name: str = "rca_docs", reset: bool = False) -> None:
        self.client = chromadb.PersistentClient(path=str(settings.CHROMA_DB_DIR))
        if reset:
            try:
                self.client.delete_collection(collection_name)
            except Exception:
                pass
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not doc_ids:
            return
        self.collection.upsert(
            ids=doc_ids,
            documents=texts,
            metadatas=metadatas or [{} for _ in doc_ids],
        )

    def index_incident_logs(self, incident: Dict[str, Any]) -> int:
        """Index an incident's log lines into ChromaDB."""
        inc_id = incident["incident_id"]
        doc_ids, texts, metadatas = [], [], []

        for idx, log in enumerate(incident.get("logs", [])):
            doc_ids.append(f"{inc_id}:log:{idx}")
            text = (
                f"[{log.get('timestamp', '')}] "
                f"[{log.get('service', 'unknown')}] "
                f"{log.get('level', 'INFO')}: {log.get('message', '')}"
            )
            texts.append(text)
            metadatas.append(
                {
                    "incident_id": inc_id,
                    "doc_type": "log",
                    "service": log.get("service", "unknown"),
                    "timestamp": log.get("timestamp", ""),
                    "level": log.get("level", "INFO"),
                }
            )

        self.add_documents(doc_ids, texts, metadatas)
        return len(doc_ids)

    def index_runbooks(self, runbooks: List[Dict[str, Any]]) -> int:
        """Index runbook entries or past incident summaries."""
        doc_ids, texts, metadatas = [], [], []

        for idx, rb in enumerate(runbooks):
            doc_ids.append(f"runbook:{rb.get('id', idx)}")
            texts.append(f"{rb.get('title', '')}\n{rb.get('content', '')}")
            metadatas.append(
                {
                    "doc_type": "runbook",
                    "service": rb.get("service", "general"),
                    "title": rb.get("title", ""),
                }
            )

        self.add_documents(doc_ids, texts, metadatas)
        return len(doc_ids)

    def search(
        self,
        query: str,
        top_k: int = settings.RAG_TOP_K,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search returning text, metadata, and distance."""
        kwargs: Dict[str, Any] = {
            "query_texts": [query],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        output: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            output.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "distance": round(float(dist), 4),
                }
            )
        return output