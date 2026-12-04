"""Paths and LLM settings. Any OpenAI-compatible endpoint works; Groq's free tier is the default."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "corpus"
SOURCES_FILE = ROOT / "data" / "sources.txt"

PROVIDERS = {
    "Groq": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile", "env": "GROQ_API_KEY"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "env": "OPENAI_API_KEY"},
    "Ollama (local)": {"base_url": "http://localhost:11434/v1", "model": "llama3.1", "env": "OLLAMA_API_KEY"},
}


@dataclass
class LLMSettings:
    base_url: str
    model: str
    api_key: str | None

    @classmethod
    def from_env(cls, provider: str = "Groq") -> LLMSettings:
        p = PROVIDERS[provider]
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", p["base_url"]),
            model=os.environ.get("LLM_MODEL", p["model"]),
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get(p["env"]),
        )
