# IncidentGraph

Finds the likely root cause of a software incident and shows the evidence for it.

**Status:** working prototype · **Python:** 3.12 · **License:** not chosen yet

## Contents

[Overview](#overview) · [Tech stack](#tech-stack) · [Structure](#folder-structure) · [Setup](#prerequisites-and-setup) · [Run](#installation-and-running) · [Usage](#usage) · [Testing](#testing-and-evaluation) · [Roadmap](#status-and-roadmap) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing-license-and-contact)

## Overview

When an application fails, engineers search logs, metrics and recent changes by hand. IncidentGraph gathers that evidence with a set of agents and ranks the suspected services. It is meant for on-call engineers and for learning agentic RAG.

- Follows service dependencies up to 2 hops
- Runs log, metric and change agents in parallel
- Rejects causes that cite missing or unrelated evidence
- Works offline with rules (no AI) or with an LLM
- Compares four diagnosis approaches

```mermaid
flowchart LR
  A[Alert] --> T[Triage: dependencies]
  T --> L[Log agent]
  T --> M[Metric agent]
  T --> C[Change agent]
  L --> H[Hypothesis]
  M --> H
  C --> H
  H --> V[Verifier]
  V -->|rejected, max 2 retries| H
  V --> R[Report]
Tech stackAreaUsed nowPlannedBackendPython, FastAPI, PydanticFrontendStreamlitAgentsPlain Python workflowLangGraphRetrievalIn-memory TF-IDF and keywordspgvector embeddingsGraphIn-memory traversalNeo4j (writer exists, not connected)LLMAny OpenAI-compatible APIMLQLoRA script for Qwen3.5-4B (untested)Fine-tuned verifierServicesDocker Compose: Neo4j, PostgresFolder structurePlaintextbackend/app/    agents, api, core, graph, ingestion, rag, tools
backend/tests/  API and verifier tests
frontend/       Streamlit page
ml/             data_prep, training, evaluation
data/           cases (agent input), labels (answers)
eval/           baselines, run_eval.py
config/         app, model and collection settings
scripts/        fault injection, dataset download
docs/           product requirements (PRD)
Prerequisites and setupPython 3.12 and Gitmake (on Windows, use WSL)Docker with Compose (only for Neo4j and Postgres; the sample does not need it)A GPU (only for fine-tuning)Copy .env.example to .env. Never commit .env.Code snippetLLM_API_KEY=
LLM_MODEL=
LLM_BASE_URL=            # leave empty for offline rules mode
NEO4J_PASSWORD=change-me-123
POSTGRES_PASSWORD=change-me-123
Config fileControlsconfig/app.yamlretries, graph hopsconfig/collect.yamlPrometheus, Jaeger, metric queriesconfig/model.yamlfine-tuning settingsInstallation and runningBashgit clone <your-repository-url> incidentgraph
cd incidentgraph
python3.12 -m venv .venv
source .venv/bin/activate
cp .env.example .env
make setup
make db          # optional: starts Neo4j and Postgres
make api         # terminal 1
make ui          # terminal 2 (activate .venv first)
ServiceAddressAPI docshttp://localhost:8000/docsWeb pagehttp://localhost:8501Neo4j browserhttp://localhost:7474UsageWeb page: choose INC-001, then select Investigate.API:Bashcurl http://localhost:8000/cases
curl -X POST http://localhost:8000/incidents/INC-001
In offline mode the top result is payment, with cited logs, a metric and a deployment.Collect a real case from the OpenTelemetry Demo (untested; check URLs, flag names and queries for your version). logs.jsonl needs one object per line with t (Unix seconds), service, level and msg, and must contain the logs from the fault period when the script finishes.Bashpython scripts/inject_fault.py \
  --flags ../opentelemetry-demo/src/flagd/demo.flagd.json \
  --flag paymentFailure --variant 100% \
  --service payment --logs logs.jsonl
Testing and evaluationBashmake test        # 3 tests
make eval        # compares B1 LLM, B2 vector, B3 graph, Full
make pipeline    # tests, evaluation, training pairs
Results are saved to eval/results/summary.csv.LimitationsThe repository has only one made-up case. All four systems solve it, so the scores prove nothing about accuracy.Offline mode uses rules, not an LLM.The verifier checks evidence IDs and services, not whether the text is true.Planned data: RCAEval and injected demo faults. Both use injected faults, not production incidents.Status and roadmapWorks and tested: sample diagnosis, API tests, evaluation script, training-pair generation.Written but untested: web page, LLM mode, Neo4j writer, Docker Compose, data collection, download, fine-tuning, CI.Next steps[ ] Collect real demo cases[ ] Convert RCAEval into the case format[ ] Connect Neo4j, pgvector and LangGraph[ ] Add human approval, similar-incident search, cost tracking and run limits[ ] Generate verifier predictions for model comparison[ ] Add a demo GIF and measured resultsTroubleshootingProblemFixPort already in use (8000, 8501, 5432, 7474, 7687)Stop the other program or change the portNo module named ...Activate .venv, then run make setupLLM returns 401Check LLM_API_KEY and LLM_BASE_URLResults ignore your modelSet both the key and base URL, plus LLM_MODELNeo4j will not startSet a password of at least 8 characters in .env; check docker compose logs neo4j"No training pairs for train_systems"Expected until RCAEval cases are convertedWeb page cannot reach backendStart make api firstContributing, license and contactOpen an issue first for large changes. For a pull request, create a branch, run make test, and describe what changed.No license has been chosen. Add a LICENSE file (MIT is a common choice) before inviting reuse. Dataset and model licenses apply separately.Maintainer:  ·
<ElicitationsGroup message="What would you like to do next?">
  <Elicitation label="Adapt this exact README to D:\AI-RCA-System" query="Rewrite this exact README layout so every file path, command, tech stack row, and benchmark number matches my D:\AI-RCA-System repo."/>
  <Elicitation label="Give me Git commands to push to GitHub" query="Give me the exact Git commands to initialize and push D:\AI-RCA-System to a new GitHub repository."/>
</ElicitationsGroup>