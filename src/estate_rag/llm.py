"""Thin chat-completion wrapper so the rest of the code does not depend on one vendor."""

from __future__ import annotations

import time
from typing import Protocol

from .config import LLMSettings


class ChatModel(Protocol):
    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...


class OpenAICompatibleLLM:
    """Works with Groq, OpenAI, Ollama and any other OpenAI-compatible server."""

    def __init__(self, settings: LLMSettings):
        from openai import OpenAI

        if not settings.api_key and "localhost" not in settings.base_url:
            raise ValueError("No API key set. Add GROQ_API_KEY (free at console.groq.com) or enter it in the app.")
        self.settings = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key or "ollama", timeout=60)

    def complete(self, system: str, user: str, temperature: float = 0.0, retries: int = 4) -> str:
        from openai import RateLimitError

        for attempt in range(retries + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.settings.model,
                    temperature=temperature,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                return (r.choices[0].message.content or "").strip()
            except RateLimitError:  # free tiers limit tokens per minute: wait and try again
                if attempt == retries:
                    raise
                time.sleep(min(60, 8 * 2**attempt))
        return ""
