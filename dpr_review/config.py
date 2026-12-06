"""Central configuration. Everything is overridable from environment variables or a .env file."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # dotenv is optional
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if load_dotenv:
    load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


STORAGE_DIR = Path(os.getenv("DPR_STORAGE_DIR", ROOT / "storage"))
RAW_DIR = STORAGE_DIR / "raw"
CACHE_DIR = STORAGE_DIR / "cache"
DB_PATH = Path(os.getenv("DPR_DB_PATH", STORAGE_DIR / "dpr.sqlite"))

MAX_FILE_MB = int(os.getenv("DPR_MAX_FILE_MB", "300"))
MAX_PAGES = int(os.getenv("DPR_MAX_PAGES", "5000"))

# --- Model providers -------------------------------------------------------
# none   : no model at all. Deterministic pipeline runs; AI steps stay "pending".
# gemini : Google Gemini API (cloud). Requires GEMINI_API_KEY and ALLOW_CLOUD_LLM=true.
# ollama : local model served by Ollama (install later; no code change needed).
# nebius : Nebius Token Factory (cloud, OpenAI-compatible). Requires NEBIUS_API_KEY and ALLOW_CLOUD_LLM=true.
# LLM_FALLBACK names a second provider used when the first fails or cannot do a task (e.g. embeddings).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").strip().lower()
LLM_FALLBACK = os.getenv("LLM_FALLBACK", "").strip().lower()
ALLOW_CLOUD_LLM = _bool("ALLOW_CLOUD_LLM", False)  # off by default: sample-data terms forbid sharing

NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY", "")
NEBIUS_BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.eu-south1.nebius.com/v1/")
NEBIUS_MODEL = os.getenv("NEBIUS_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
NEBIUS_RPM = int(os.getenv("NEBIUS_RPM", "60"))              # the account allows far more; stay polite
NEBIUS_TIMEOUT_S = int(os.getenv("NEBIUS_TIMEOUT_S", "180"))  # scanned pages produce long answers
NEBIUS_MAX_TOKENS = int(os.getenv("NEBIUS_MAX_TOKENS", "16000"))
NEBIUS_REASONING_EFFORT = os.getenv("NEBIUS_REASONING_EFFORT", "none")  # "" = the model default

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# tried in order when the primary is overloaded (503) or not offered to this key (404)
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_EMBED_TOKENS_PER_BATCH = int(os.getenv("GEMINI_EMBED_TOKENS_PER_BATCH", "15000"))  # free tier: 30k/min
GEMINI_RPM = int(os.getenv("GEMINI_RPM", "8"))  # stay under the free-tier per-minute limit
GEMINI_TIMEOUT_S = int(os.getenv("GEMINI_TIMEOUT_S", "90"))      # per request
GEMINI_COOLDOWN_S = int(os.getenv("GEMINI_COOLDOWN_S", "300"))   # skip an overloaded model this long

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")

# --- Validation tolerances ---------------------------------------------------
LENGTH_TOLERANCE_M = float(os.getenv("DPR_LENGTH_TOLERANCE_M", "0.5"))

for _d in (STORAGE_DIR, RAW_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
