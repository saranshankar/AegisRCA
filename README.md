# IncidentGraph

A multi-agent GraphRAG system that investigates software incidents across logs, metrics, traces, deployments, and past incidents — and proves every root-cause claim with verified evidence IDs.

**Status:** Complete portfolio release (`34/34` tests passing; fine-tuned LoRA verifier + live 4-system Ollama benchmark completed) · **Python:** 3.11 · **License:** [MIT](LICENSE)

## Table of Contents

- [Overview & Features](#overview--features)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Tech Stack & Folder Structure](#tech-stack--folder-structure)
- [Prerequisites & Environment Setup](#prerequisites--environment-setup)
- [Installation & Running Locally](#installation--running-locally)
- [Usage & Examples](#usage--examples)
- [Testing & Evaluation](#testing--evaluation)
- [End-to-End 4-System Benchmark (Real RCAEval RE2-TT — Unseen System)](#end-to-end-4-system-benchmark-real-rcaeval-re2-tt--unseen-system)
- [Verifier Fine-Tuning Results (Phase 6 — Real RCAEval RE2 Telemetry)](#verifier-fine-tuning-results-phase-6--real-rcaeval-re2-telemetry)
- [Status, Limitations & Roadmap](#status-limitations--roadmap)
- [Troubleshooting](#troubleshooting)
- [Contributing, License & Contact](#contributing-license--contact)

---

## Overview & Features

When a microservice application fails, on-call engineers inspect logs, metrics, distributed traces, recent deployments, and past incidents by hand. **IncidentGraph** automates that investigation with a LangGraph multi-agent workflow, enforces strict evidence-ID verification, logs every step for replay, and requires human approval before any fix runs.

Key capabilities:
- **Idempotent Temporal Knowledge Graph** (`NetworkX` + optional `Neo4j` adapter): 6 PRD node types (`Service`, `Deployment`, `Alert`, `LogPattern`, `Incident`, `Runbook`), 6 edge types (`CALLS`, `CHANGED`, `FIRED_ON`, `EMITS`, `AFFECTED`, `DOCUMENTS`), `valid_from`/`valid_to`, 2-hop BFS traversal, and strict older-only past incident filtering.
- **Hybrid Retrieval**: pure-Python `BM25Okapi` keyword search fused with persistent `ChromaDB` vector search (configured with `nomic-embed-text`) via Reciprocal Rank Fusion (RRF).
- **Multi-Agent Workflow & Strict Verifier**: parallel log, metric, trace, and deployment/history agents feed a hypothesis agent and a verifier that rejects any claim with missing or fabricated evidence IDs (max 2 retries → `insufficient_evidence`).
- **Safety & Hard Limits**: `<untrusted_telemetry>` prompt-injection escaping, tool retries (2×), hard caps on tool calls, tokens, and runtime (8 minutes), and human-only approval (`auto_executed: false`).
- **Fair 4-Way Benchmark & Ablations**: compares `plain_llm`, `vector_rag`, `graph_rag`, and `multi_agent` on identical data sources with labels strictly separated from agent inputs, plus `without_verifier` and `without_graph` ablations and case-level bootstrap 95% confidence intervals.
- **API & Web UI**: `FastAPI` REST endpoints + `Streamlit` UI with both **Live API** and zero-cost **Local Replay** modes.

---

## Architecture

```mermaid
flowchart LR
  A[Alert + Telemetry] --> T[Triage Agent<br/>2-hop KG scope]
  T --> L[Log Agent<br/>BM25 + ChromaDB]
  T --> M[Metric Agent]
  T --> Tr[Trace Agent]
  T --> D[Deploy & History Agent<br/>strictly older incidents]
  L --> H[Hypothesis Agent<br/>untrusted-data framing]
  M --> H
  Tr --> H
  D --> H
  H --> V[Strict Evidence-ID Verifier]
  V -->|rejected, max 2 retries| H
  V -->|verified or insufficient_evidence| G[Human Approval Gate<br/>nothing auto-executes]
  G --> R[PRD JSON Report + JSONL Trace]
```

See [docs/PRD_CHANGES.md](docs/PRD_CHANGES.md) for PRD v1.1 implementation decisions (keeping LangGraph/Ollama/ChromaDB/NetworkX, adding BM25, dropping Postgres/pgvector, Neo4j adapter added in Phase 5, local JSONL tracing first).

---

## Dataset

This project uses the public **[RCAEval](https://github.com/phamquiluan/RCAEval)** microservice root-cause benchmark (Parquet release on **[Hugging Face: `phamquiluan/RCAEval`](https://huggingface.co/datasets/phamquiluan/RCAEval)**, licensed under **CC BY 4.0**).

| Subset / Artifact | Systems | Cases / Pairs | Data Types Included | Used For |
|---|---|---:|---|---|
| **RCAEval RE2** *(downloaded locally, gitignored)* | Online Boutique (`90`), Sock Shop (`90`), Train Ticket (`70`) | **250** failure cases (`cpu`, `delay`, `disk`, `loss`, `mem`, `socket`) | `metrics.parquet`, `logs.parquet`, `inject_time.txt` | Preprocessing & evaluation |
| **Verifier dataset** (`data/finetune/`) | Train/Val: OB + SS · **Test: TT (unseen)** | **1,506** balanced pairs (`930` train / `150` val / `426` test) | Claim + real metric/log snippets (`supported`, `not_supported`, `not_enough_information`) | Fine-tuning & testing LoRA verifier |
| **Live 4-system benchmark** (`data/processed/rcaeval_bench_*.jsonl`) | Train Ticket (unseen, 4 services) | **14** cases (`12` faults × 6 types + `2` pre-fault healthy baselines) | Real metrics + logs (top 12 each) | End-to-end Ollama 4-system comparison |

**Download & reproduce locally** *(raw Parquet files are not committed to Git)*:
```powershell
.\.venv\Scripts\python.exe -m ml.download_rcaeval --out-dir data\raw\rcaeval
.\.venv\Scripts\python.exe -m ml.build_pairs --rcaeval-dir data\raw\rcaeval --out-dir data\finetune --test-system tt
.\.venv\Scripts\python.exe -m scripts.build_live_bench
```

> **Honest dataset notes:**
> - **No fabricated fields:** RCAEval RE2 does **not** contain deployment events or past incident archives; compact `traces.parquet` files were skipped for storage/speed, so `data_availability` explicitly marks traces, deployments, and past incidents as unavailable.
> - **Injected testbed faults:** RCAEval uses real microservice telemetry from testbed apps with injected faults — not production customer incidents.
> - **Zero leakage:** Labels are stored separately from agent inputs, and the LoRA verifier test split holds out the entire *Train Ticket* system so service names cannot be memorized.

---

## Tech Stack & Folder Structure

| Layer | Technology |
|---|---|
| Language | Python 3.11 (pinned in `requirements.txt`) |
| Agent Workflow | LangGraph (`1.3.6`) |
| LLM & Embeddings | Ollama (`qwen2.5:3b-instruct` / `7b-instruct`, `nomic-embed-text`) |
| Retrieval | Pure-Python BM25 + ChromaDB (`1.5.9`) with RRF |
| Knowledge Graph | NetworkX (`3.6.1`, default) + optional Neo4j adapter (`graph/neo4j_store.py`) |
| API & UI | FastAPI (`0.168.5`), Uvicorn (`0.58.0`), Streamlit (`1.69.0`), Pydantic (`2.14.4`) |
| Evaluation & Plots | Pandas (`3.1.2`), NumPy (`2.4.6`), Matplotlib (`3.11.2`), PyArrow (`26.0.1`) |
| Testing & CI | pytest (`9.2.0`), GitHub Actions (`.github/workflows/ci.yml`), Docker Compose |

```text
AI-RCA-System/
├── agents/                 # LangGraph state, workflow, triage/log/metric/trace/deploy/hypothesis/verifier/human_gate
├── api/                    # FastAPI app (main.py) & local JSON store (store.py)
├── config/                 # settings.py (env-driven paths, models, limits)
├── core/                   # schemas.py (PRD JSON), limits.py, tracing.py, prompts.py
├── data/
│   ├── raw/runbooks/       # 8 generic SRE Markdown runbooks
│   └── processed/          # incidents.jsonl & separate labels.jsonl (plus dev/test splits)
├── docs/                   # PRD_CHANGES.md (v1.1 overrides)
├── eval/                   # metrics.py, stats.py (bootstrap CI), ablations.py, run_benchmark.py
├── graph/                  # schema.py, build_kg.py, query_kg.py, neo4j_store.py
├── rag/                    # evidence.py, vector_store.py, hybrid_search.py, baseline_*.py
├── results/                # comparison_table.csv, raw_runs/, figures/ (traces/ & api_runs/ gitignored)
├── scripts/                # prepare_data.py, collect_otel.py, fault_injector.py, convert_rcaeval.py,
│                           # build_dataset.py, index_runbooks.py, plot_results.py
├── tests/                  # test_phase1.py .. test_phase5.py
├── ui/                     # Streamlit web interface (app.py)
├── .github/workflows/      # ci.yml (runs pytest on push/PR)
├── .env.example            # Copy to .env (never commit .env)
├── Dockerfile
├── docker-compose.yml      # Neo4j + FastAPI + Streamlit
├── requirements.txt        # Exact pinned versions
└── README.md
```

---

## Prerequisites & Environment Setup

- **Python 3.11** and **Git**
- **Ollama** (for live LLM & embeddings): pull your models with:
  ```powershell
  ollama pull qwen2.5:3b-instruct
  ollama pull nomic-embed-text
  ```
  *(On 7–8 GB RAM laptops, `qwen2.5:3b-instruct` fits comfortably in 4 GB VRAM and runs much faster than `7b`.)*
- **Docker Desktop** (optional — only needed for `docker compose up` with Neo4j)

Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Never commit `.env` (already listed in `.gitignore`).

---

## Installation & Running Locally

```powershell
git clone https://github.com/saranshankar/AegisRCA.git
cd AegisRCA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the FastAPI backend (Terminal 1):
```powershell
.\.venv\Scripts\uvicorn.exe api.main:app --reload --port 8000
```

Start the Streamlit UI (Terminal 2):
```powershell
.\.venv\Scripts\streamlit.exe run ui/app.py
```

| Service | Local Address | Starts With |
|---|---|---|
| Streamlit UI | `http://localhost:8501` | `streamlit run ui/app.py` |
| FastAPI Docs | `http://localhost:8000/docs` | `uvicorn api.main:app --reload --port 8000` |
| Neo4j Browser *(optional)* | `http://localhost:7474` | `docker compose up --build` |

> *Note: `localhost` addresses only open on **your own machine** after starting the corresponding local service above — they are not hosted public links.*

Docker Compose *(optional)*:
```powershell
docker compose up --build
```

---

## Usage & Examples

### API workflow (PowerShell)
```powershell
# List available label-free cases
Invoke-RestMethod http://localhost:8000/cases

# Start an investigation (returns exact PRD report JSON)
Invoke-RestMethod -Method Post -Uri http://localhost:8000/incidents `
  -ContentType "application/json" -Body '{"incident_id":"INC-001"}'

# Fetch report, evidence map, and approval status
Invoke-RestMethod http://localhost:8000/incidents/INC-001

# Replay step-by-step agent trace
Invoke-RestMethod http://localhost:8000/incidents/INC-001/steps

# Record human approval (never executes automatically)
Invoke-RestMethod -Method Post -Uri http://localhost:8000/incidents/INC-001/approval `
  -ContentType "application/json" -Body '{"decision":"approved","reviewer":"alice","note":"Verified evidence"}'
```

### Example PRD Report JSON format
```json
{
  "incident_id": "INC-001",
  "status": "diagnosed",
  "causes": [
    {
      "rank": 1,
      "service": "paymentservice",
      "fault_type": "bad_config_deploy",
      "confidence": 0.85,
      "claims": [
        {"text": "Timeout lowered to 50ms", "evidence_ids": ["dep-101", "log-2"]}
      ]
    }
  ],
  "suggested_action": "Rollback paymentservice timeout to 2000ms after human approval.",
  "cost_usd": 0.0,
  "duration_s": 0.0
}
```

### Data Pipeline (RCAEval — recommended for laptops with <16 GB RAM)
1. Download **RCAEval** (CC BY 4.0, RE2 + RE3 Parquet recommended via `huggingface.co/datasets/phamquiluan/RCAEval`).
2. Convert & build the stratified **60-case split** (23 dev / 37 test):
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.convert_rcaeval --input-dir data\raw\rcaeval
   .\.venv\Scripts\python.exe -m scripts.build_dataset --cases-dir data\raw\rcaeval_converted\cases --labels-dir data\raw\rcaeval_converted\labels
   .\.venv\Scripts\python.exe -m scripts.index_runbooks
   ```

---

## Testing & Evaluation

Run all automated tests (offline, deterministic):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run the 4-way benchmark (requires Ollama running with `nomic-embed-text` pulled):
```powershell
.\.venv\Scripts\python.exe -m eval.run_benchmark
.\.venv\Scripts\python.exe -m scripts.plot_results
```

Statistical evaluation helpers in `eval/stats.py` compute Top-1/Top-3 accuracy with **case-level bootstrap 95% confidence intervals**, fault-type accuracy, false alarm rate (healthy cases), grounded claim rate, median & p95 latency, average USD cost, and export a **50-claim human audit CSV** (`export_claim_audit_sample`).

---

## End-to-End 4-System Benchmark (Real RCAEval RE2-TT — Unseen System)

Evaluated all 4 systems with **`qwen2.5:3b-instruct`** + **`nomic-embed-text`** (`temperature=0.0`, `num_predict=512`, `timeout=90s`) on **14 diverse real unseen *Train Ticket* cases** (`12` faults across `cpu`, `delay`, `disk`, `loss`, `mem`, `socket` and 4 services: `ts-auth-service`, `ts-order-service`, `ts-route-service`, `ts-train-service`, plus `2` pre-fault healthy baselines).

| System | Top-1 (95% CI) | Top-3 (95% CI) | Grounded Claims | False Alarms | Median Lat | p95 Lat | Avg Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `plain_llm` | `0.0%` (0.0–0.0) | `33.3%` (8.3–66.7) | `100.0%` (23/23) | `100.0%` (2/2) | `8.47s` | `13.50s` | `$0.00` |
| `vector_rag` | `0.0%` (0.0–0.0) | `33.3%` (8.3–66.7) | `85.7%` (24/28) | `100.0%` (2/2) | `9.98s` | `19.50s` | `$0.00` |
| **`graph_rag`** | **`33.3%`** (8.3–58.3) | **`66.7%`** (41.7–91.7) | `89.5%` (17/19) | `100.0%` (2/2) | **`6.39s`** | `14.41s` | `$0.00` |
| **`multi_agent`** | **`33.3%`** (8.3–58.3) | `41.7%` (16.7–66.7) | **`100.0%`** (14/14) | `100.0%` (2/2) | `9.82s` | `27.56s` | `$0.00` |

**Honest findings & what failed:**
- **Where the Knowledge Graph won:** Adding 2-hop dependency scoping lifted Top-1 from `0.0%` → **`33.3%`** (+33.3 pts) and `graph_rag` doubled Top-3 from `33.3%` → **`66.7%`**.
- **Where `multi_agent` won vs. lost:** The verifier loop reached **`100.0%` (`14/14`) exact evidence-ID grounding** (vs `89.5%` for `graph_rag` and `85.7%` for `vector_rag`), but lost to `graph_rag` on Top-3 (`41.7%` vs `66.7%`) and latency (`9.82s` vs `6.39s` median; `27.56s` vs `14.41s` p95).
- **What failed across all systems:** `100%` false alarm rate on the 2 healthy baselines (`qwen2.5:3b-instruct` always named a faulty service), `0.0%` fault-type exact-match accuracy (taxonomy/prompt mismatch), and `0/3` on `ts-train-service` (missing from the static `RCAEVAL_TOPOLOGIES["train_ticket"]` map). Wide 95% CIs reflect the small `n=12` fault sample.
- Charts: [accuracy_comparison.png](results/figures/accuracy_comparison.png) · [latency_comparison.png](results/figures/latency_comparison.png) · Raw CSV: [rcaeval_live_comparison.csv](results/rcaeval_live_comparison.csv) · Metadata: [rcaeval_live_comparison.metadata.json](results/rcaeval_live_comparison.metadata.json).

---

## Verifier Fine-Tuning Results (Phase 6 — Real RCAEval RE2 Telemetry)

Trained `Qwen/Qwen2.5-0.5B-Instruct` with **LoRA** (`r=16, alpha=32`, `2.16M` trainable params = `0.44%`, `bfloat16`, 3 epochs on RTX 3050 4 GB Laptop GPU) on **250 real RCAEval RE2 cases** (`metrics.parquet` + `logs.parquet`, CC BY 4.0) with a **strict system-level split**:
- **Train:** `930` pairs (*Online Boutique* + *Sock Shop*)
- **Val:** `150` pairs (held-out *OB + SS* cases)
- **Test (100% unseen system):** `426` pairs (*Train Ticket*, balanced 142/142/142, `max_len=1024`, zero truncated prompts)

| Model | Accuracy | Macro-F1 | False-Pass Rate *(lower is better)* | Unparseable | Avg Latency *(bs=8)* |
|---|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen2.5-0.5B-Instruct` | `41.78%` | `37.50%` | `2.11%` (6/284) | `0` | `97.5 ms` |
| **Fine-tuned LoRA** (`ml/models/qwen25_05b_verifier_lora`) | **`95.07%`** | **`95.10%`** | **`0.70%`** (2/284) | `0` | `118.2 ms` |
| **Delta** | **`+53.29 pts`** | **`+57.60 pts`** | **`-1.41 pts` (3× fewer)** | — | — |

Per-class test metrics (fine-tuned): `supported` F1 `98.23%`, `not_supported` F1 `93.02%`, `not_enough_information` F1 `94.03%`. Of 21 total errors (out of 426), 16 were conservative (`not_enough_information` → `not_supported`), 3 were `supported` → `not_supported`, and only **2 were false passes** (both `wrong_service` negatives).

> **Honest caveat:** These pairs are template-constructed from real RCAEval RE2 telemetry (not free-form human-written production postmortems), and the faults were injected on testbed microservice apps. Full results JSON: [ml/results/verifier_comparison_max1024.json](ml/results/verifier_comparison_max1024.json).

---

## Status, Limitations & Roadmap

### What is verified today
- **Tested offline with `pytest` (34/34 passing):** label separation, 2-hop KG + cycle safety, strict older-only past incidents, idempotent KG schema (`valid_from`/`valid_to`, all 6 node/edge types), Neo4j Cypher adapter (mock driver), persistent ChromaDB + `nomic-embed-text` wiring, BM25 + vector RRF hybrid search, **hybrid strict ID + LoRA semantic verifier** + `insufficient_evidence` exhaustion, hard limits & 2× tool retries, local JSONL step tracing & replay, prompt-injection containment, PRD JSON schema validation, FastAPI lifecycle & human approval (`auto_executed: false`), Streamlit syntax/helpers, OTel collector, safe `flagd` injector, RCAEval converter, stratified 23/37 dataset splitter, runbook loader/indexer, bootstrap stats, ablations, matplotlib plotting, and verifier label parser.
- **Trained & integrated (`LoRAVerifier` runtime smoke test 3/3 passed on GPU):** `Qwen/Qwen2.5-0.5B-Instruct` LoRA verifier (`41.78%` → **`95.07%`** accuracy, **`0.70%`** false-pass rate on 426 unseen *Train Ticket* pairs). Wired optionally into `agents/verifier_agent.py` via `ENABLE_LORA_VERIFIER=true`.
- **Live 4-system Ollama benchmark completed (`qwen2.5:3b-instruct` + `nomic-embed-text`):** 14 diverse unseen *Train Ticket* cases (`plain_llm`, `vector_rag`, `graph_rag`, `multi_agent`) with bootstrap 95% CIs and PNG charts.

### What is UNTESTED / pending
- **Larger 60-case / 3-run benchmark with a stronger LLM** (e.g., 7B+ or API model) and adding `ts-train-service` to the topology map.
- **Optional Qwen3.5-4B QLoRA scaling:** recipe provided in `ml/train_verifier_qwen35_4b_colab.py` for 16 GB+ Colab T4 GPUs.
- **Live Neo4j & Docker Compose stack:** written and mock-tested, not started against a running Neo4j container (7.34 GB RAM laptop).
- **Live browser click-through** of Streamlit against live Ollama.
- **Production real-time features** (intentionally out of scope for v1): streaming alert ingestion webhooks, auth/RBAC, Postgres DB.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Failed to embed/upsert ... nomic-embed-text` | Start Ollama and run `ollama pull nomic-embed-text` |
| Slow inference / RAM pressure on 8 GB laptop | Switch `MODEL_NAME=qwen2.5:3b-instruct` in `.env` |
| `Cannot reach FastAPI backend at http://localhost:8000` | Start `uvicorn api.main:app --reload --port 8000` first, or switch UI to **Local Replay** mode |
| `Need 10 fault types with >= 5 runs each` | Download both RCAEval RE2 + RE3 suites before running `build_dataset.py` |
| `NEO4J_PASSWORD environment variable is required` | Set `NEO4J_PASSWORD` (8+ chars) in `.env` |
| Port 8000 / 8501 / 7474 / 7687 already in use | Stop the conflicting process or change the port |

---

## Contributing, License & Contact

- **Contributing:** Open an issue first for major changes. Branch from `main`, ensure `pytest -v` passes, never commit `.env` or ground-truth labels inside case files, and never weaken tests.
- **License:** Distributed under the **[MIT License](LICENSE)** — © 2026 Saran S. Separate licenses apply to the [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval) dataset (**CC BY 4.0**) and downloaded models (Qwen / Ollama).
- **Maintainer:** Saran S · [github.com/saranshankar](https://github.com/saranshankar)
