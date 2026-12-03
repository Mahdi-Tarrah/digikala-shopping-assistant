"""Paths and settings.

Every value can come from an environment variable or from the git-ignored
``.env`` file in the project root (see ``.env.example``). Nothing secret is
ever written in code.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def env(name: str, default: str | None = None) -> str | None:
    """Environment variable first, then ``.env``, then the default."""
    if os.environ.get(name):
        return os.environ[name]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{name}="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
    return default


# ---------------------------------------------------------------- data
RAW_DIR = Path(env("DATA_DIR", str(ROOT / "data")))
CLEAN_DIR = RAW_DIR / "clean"
INDEX_DIR = Path(env("INDEX_DIR", str(ROOT / "index")))
CACHE_DIR = ROOT / "cache"
LOG_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = Path(env("MODELS_DIR", str(ROOT / "models")))

# ---------------------------------------------------------------- LLM
# Any OpenAI-compatible endpoint works: a hosted API, a local Ollama server
# (http://localhost:11434/v1) or vLLM.
LLM_BASE_URL = env("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = env("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
JUDGE_MODEL = env("JUDGE_MODEL", "gemma4:12b")
# Small, fast model for short structured jobs (query parsing, routing).
ROUTER_MODEL = env("ROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
LLM_MAX_CONCURRENCY = int(env("LLM_MAX_CONCURRENCY", "4"))

# Reference price for the cost report (USD per 1M tokens, input / output).
# The endpoint used for the reported runs is free, so cost is reported in
# tokens and converted at a typical small hosted model price.
PRICE_IN = float(env("PRICE_IN_PER_M", "0.15"))
PRICE_OUT = float(env("PRICE_OUT_PER_M", "0.60"))

# ---------------------------------------------------------------- embeddings
EMBED_MODEL = env("EMBED_MODEL", "Yaldat/Yalda-Embedding")

# ---------------------------------------------------------------- statistics
# Minimum labelled reviews before a product's percentages are trusted.
MIN_COMMENTS = 30
