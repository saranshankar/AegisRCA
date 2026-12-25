"""Hybrid BM25 keyword + ChromaDB vector search using Reciprocal Rank Fusion (FR-03)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from config import settings
from rag.vector_store import VectorStore


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_.-]+", str(text).lower())


class BM25Index:
    """Lightweight pure-Python BM25Okapi keyword index over evidence items."""

    def __init__(self, documents: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized = [_tokenize(d.get("text", "")) for d in documents]
        self.doc_lens = [len(t) for t in self.tokenized]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0
        self.doc_freqs: Counter[str] = Counter()
        self.tf: List[Counter[str]] = []

        for tokens in self.tokenized:
            counts = Counter(tokens)
            self.tf.append(counts)
            for term in counts:
                self.doc_freqs[term] += 1

    def search(self, query: str, top_k: int = settings.RAG_TOP_K) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
        q_tokens = _tokenize(query)
        n_docs = len(self.documents)
        scores: List[tuple[float, int]] = []

        for idx, counts in enumerate(self.tf):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, idx in scores[:top_k]:
            doc = self.documents[idx]
            results.append(
                {
                    "id": doc.get("id", ""),
                    "text": doc.get("text", ""),
                    "metadata": doc.get("metadata", {}),
                    "bm25_score": round(score, 4),
                }
            )
        return results


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    top_k: int = settings.RAG_TOP_K,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked retrieval lists via Reciprocal Rank Fusion (RRF)."""
    scores: Dict[str, float] = {}
    items_by_id: Dict[str, Dict[str, Any]] = {}

    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            doc_id = str(item.get("id") or item.get("text", "")[:40])
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            if doc_id not in items_by_id:
                items_by_id[doc_id] = dict(item)

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    fused: List[Dict[str, Any]] = []
    for doc_id, rrf_score in ordered[:top_k]:
        entry = items_by_id[doc_id]
        entry["rrf_score"] = round(rrf_score, 6)
        fused.append(entry)
    return fused


def hybrid_search(
    query: str,
    documents: List[Dict[str, Any]],
    vector_store: Optional[VectorStore] = None,
    top_k: int = settings.RAG_TOP_K,
    where: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Combine BM25 keyword search + ChromaDB vector search using RRF."""
    bm25_results = BM25Index(documents).search(query, top_k=top_k)
    vector_results: List[Dict[str, Any]] = []
    if vector_store is not None:
        vector_results = vector_store.search(query=query, top_k=top_k, where=where)

    if not vector_results:
        return bm25_results[:top_k]
    if not bm25_results:
        return vector_results[:top_k]
    return reciprocal_rank_fusion([bm25_results, vector_results], top_k=top_k)
