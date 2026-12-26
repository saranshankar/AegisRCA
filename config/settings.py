import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Base project directory: D:\AI-RCA-System
BASE_DIR = Path(__file__).resolve().parent.parent

# Data & Storage Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RUNBOOKS_DIR = RAW_DATA_DIR / "runbooks"
PROCESSED_DIR = DATA_DIR / "processed"
INCIDENTS_FILE = PROCESSED_DIR / "incidents.jsonl"
LABELS_FILE = PROCESSED_DIR / "labels.jsonl"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Results Paths
RESULTS_DIR = BASE_DIR / "results"
RAW_RUNS_DIR = RESULTS_DIR / "raw_runs"
TRACES_DIR = RESULTS_DIR / "traces"
FIGURES_DIR = RESULTS_DIR / "figures"
COMPARISON_CSV = RESULTS_DIR / "comparison_table.csv"

# Ensure critical output directories exist
for folder in (PROCESSED_DIR, CHROMA_DB_DIR, RAW_RUNS_DIR, TRACES_DIR, FIGURES_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# LLM Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5:7b-instruct")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
COST_PER_1K_TOKENS_USD = float(os.getenv("COST_PER_1K_TOKENS_USD", "0.0"))

# Agent, Limits & Evaluation Settings
MAX_VERIFY_RETRIES = int(os.getenv("MAX_VERIFY_RETRIES", "2"))
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "20"))
MAX_TOKENS_PER_RUN = int(os.getenv("MAX_TOKENS_PER_RUN", "16000"))
MAX_DURATION_S = float(os.getenv("MAX_DURATION_S", "480.0"))  # 8-minute hard stop (NFR-01)
TOOL_MAX_RETRIES = int(os.getenv("TOOL_MAX_RETRIES", "2"))    # NFR-02: retry failed tools twice
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
TEMP_WINDOW_MINUTES = int(os.getenv("TEMP_WINDOW_MINUTES", "15"))
KG_MAX_HOPS = int(os.getenv("KG_MAX_HOPS", "2"))

# Optional hybrid semantic verifier (Phase 6 LoRA adapter)
ENABLE_LORA_VERIFIER = os.getenv("ENABLE_LORA_VERIFIER", "false").lower() == "true"
LORA_VERIFIER_DIR = BASE_DIR / "ml" / "models" / "qwen25_05b_verifier_lora"
