import re
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions
from config import settings
from rag.evidence import format_log_evidence


def _default_collection_name(model_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name).strip("_").lower()
    return f"rca_docs_{safe}" if safe else "rca_docs"


def build_ollama_embedding_function(
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> embedding_functions.OllamaEmbeddingFunction:
    """Create a ChromaDB embedding function backed by the configured Ollama model."""
    return embedding_functions.OllamaEmbeddingFunction(
        url=base_url or settings.OLLAMA_BASE_URL,
        model_name=model_name or settings.EMBEDDING_MODEL,
        timeout=60,
    )


class VectorStore:
    """Persistent ChromaDB wrapper for logs, runbooks, and past incident reports."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        reset: bool = False,
        persist_dir: Optional[str] = None,
        embedding_function: Optional[Any] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        self.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        self.collection_name = collection_name or _default_collection_name(self.embedding_model)
        self.client = chromadb.PersistentClient(path=str(persist_dir or settings.CHROMA_DB_DIR))

        if embedding_function is None:
            embedding_function = build_ollama_embedding_function(
                model_name=self.embedding_model,
                base_url=settings.OLLAMA_BASE_URL,
            )
        self.embedding_function = embedding_function

        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
        )

    def add_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not doc_ids:
            return
        try:
            self.collection.upsert(
                ids=doc_ids,
                documents=texts,
                metadatas=metadatas or [{} for _ in doc_ids],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to embed/upsert documents using model '{self.embedding_model}' "
                f"at '{settings.OLLAMA_BASE_URL}'. Ensure Ollama is running and run: "
                f"ollama pull {self.embedding_model}"
            ) from exc

    def index_incident_logs(self, incident: Dict[str, Any]) -> int:
        """Index an incident's log lines with stable evidence IDs into ChromaDB."""
        inc_id = incident["incident_id"]
        log_items = format_log_evidence(incident)
        doc_ids, texts, metadatas = [], [], []

        for item in log_items:
            doc_ids.append(f"{inc_id}:{item['id']}")
            texts.append(item["text"])
            metadatas.append(
                {
                    "incident_id": inc_id,
                    "evidence_id": item["id"],
                    "doc_type": "log",
                    "service": item["service"],
                    "timestamp": item["timestamp"],
                    "level": item["level"],
                }
            )

        self.add_documents(doc_ids, texts, metadatas)
        return len(doc_ids)

    def index_runbooks(self, runbooks: List[Dict[str, Any]]) -> int:
        """Index runbook entries with stable evidence IDs."""
        doc_ids, texts, metadatas = [], [], []

        for idx, rb in enumerate(runbooks):
            ev_id = str(rb.get("id") or f"runbook-{idx}")
            doc_ids.append(f"runbook:{ev_id}")
            texts.append(f"[{ev_id}] {rb.get('title', '')}\n{rb.get('content', '')}")
            metadatas.append(
                {
                    "evidence_id": ev_id,
                    "doc_type": "runbook",
                    "service": rb.get("service", "general"),
                    "title": rb.get("title", ""),
                }
            )

        self.add_documents(doc_ids, texts, metadatas)
        return len(doc_ids)

    def count(self) -> int:
        return self.collection.count()

    def search(
        self,
        query: str,
        top_k: int = settings.RAG_TOP_K,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search returning evidence ID, text, metadata, and distance."""
        total = self.collection.count()
        if total == 0:
            return []

        kwargs: Dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(top_k, total),
        }
        if where:
            kwargs["where"] = where

        try:
            results = self.collection.query(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to query vector store using model '{self.embedding_model}' "
                f"at '{settings.OLLAMA_BASE_URL}'. Ensure Ollama is running and run: "
                f"ollama pull {self.embedding_model}"
            ) from exc

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        output: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            output.append(
                {
                    "id": (meta or {}).get("evidence_id", ""),
                    "text": doc,
                    "metadata": meta,
                    "distance": round(float(dist), 4),
                }
            )
        return output
