"""Runtime configuration loaded strictly from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "demo").strip().lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "1800"))
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "5"))
    port: int = int(os.getenv("PORT", "8000"))
    kb_dir: Path = BASE_DIR / "data" / "knowledge_base"
    metrics_csv: Path = BASE_DIR / "data" / "metrics_sample.csv"
    eval_dataset: Path = BASE_DIR / "data" / "eval_dataset.json"
    web_dir: Path = BASE_DIR / "web"


settings = Settings()

# Approximate pricing per 1,000 tokens (USD) for transparent telemetry
PROVIDER_PRICING = {
    "demo": {"input": 0.0, "output": 0.0},
    "ollama": {"input": 0.0, "output": 0.0},
    "gemini": {"input": 0.0001, "output": 0.0004},
    "openai": {"input": 0.00015, "output": 0.0006},
}
