# IncidentGraph PRD Change Log

| Version | Date | Summary of Changes |
|---|---|---|
| 1.0 | 2026-12-25 | Initial PRD (`docs/IncidentGraph_PRD_v1.pdf`). |
| 1.1 | 2026-12-25 | Implementation decisions overriding v1.0 (approved in Master Prompt). |

## Version 1.1 Overrides (Effective Phase 1+)

These decisions override `IncidentGraph_PRD_v1.pdf` where they differ:

1. **Keep existing repository layout** (`agents/`, `config/`, `data/`, `eval/`, `graph/`, `rag/`, `results/`, `scripts/`, `tests/`) instead of replacing it with the starter zip.
2. **Core stack (Phases 1–4):**
   - Keep **LangGraph**, **Ollama** (local LLM & embeddings), **ChromaDB**, and **NetworkX**.
   - Add **BM25** (`rank-bm25`) alongside ChromaDB for hybrid keyword + vector retrieval (FR-03).
3. **Graph & vector storage changes:**
   - **Neo4j** is added in **Phase 5** (FR-02 persistent graph + FR-12 similar past incidents).
   - **Postgres + pgvector** is **dropped** in favor of ChromaDB + BM25.
4. **Web & API layer (Phase 4):**
   - **FastAPI** for REST endpoints and **Streamlit** for the web UI.
5. **Observability / step tracing (Phase 3):**
   - Save every step trace to **local JSONL** files first (FR-08). **Langfuse** is optional.
6. **Optional Verifier fine-tuning (Phase 6):**
   - Fine-tune **only the Verifier** (Qwen3.5-4B QLoRA, optionally Gemma 4 E4B), and only **after all MUST requirements pass**.
7. **Evaluation fairness & anti-cheating (Phase 1+):**
   - Ground-truth labels are stored separately in `data/processed/labels.jsonl` and never passed to agents.
   - All four systems (`plain_llm`, `vector_rag`, `graph_rag`, `multi_agent`) receive the same data types; `plain_llm` receives a fixed truncated sample.
   - Every evidence item receives a stable ID; verifier rejects missing or fabricated IDs and returns `insufficient_evidence` after max retries.
