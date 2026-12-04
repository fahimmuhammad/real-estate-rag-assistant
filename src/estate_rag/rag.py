"""Answer a question from retrieved chunks, with numbered citations back to the sources."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import ChatModel
from .settings import retrieval_config
from .store import Hit, VectorStore

SYSTEM = """You are a real-estate research assistant. Answer the question using ONLY the numbered
sources below. Cite every fact with its source number in square brackets, like [1] or [2][3].
If the sources do not contain the answer, reply exactly: "I couldn't find that in the loaded sources."
Write a clear answer of at most about 150 words. Do not add facts from outside the sources."""

NOT_FOUND = "I couldn't find that in the loaded sources."


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    cited: list[int]  # source numbers the model actually cited (1-based)


def normalise_citations(text: str) -> str:
    """Some models (e.g. gpt-oss) cite as 【1】 or 【1†L1-L4】; turn those into [1]."""
    return re.sub(r"\s*【(\d+)(?:†[^】]*)?】", r" [\1]", text).strip()


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.title} ({h.source})\n{h.text}" for i, h in enumerate(hits, 1))


def retrieve(question: str, store: VectorStore, k: int | None = None, min_similarity: float = 0.2) -> list[Hit]:
    cfg = retrieval_config()
    hits = store.search(question, k=k or cfg["k"], mmr=cfg["mode"] == "dense+mmr", hybrid=cfg["mode"] == "hybrid")
    return [h for h in hits if h.similarity >= min_similarity]


def answer(question: str, store: VectorStore, llm: ChatModel, k: int | None = None, min_similarity: float = 0.2) -> Answer:
    hits = retrieve(question, store, k, min_similarity)
    if not hits:  # nothing relevant: don't ask the model to make something up
        return Answer(question, NOT_FOUND, [], [])
    text = normalise_citations(llm.complete(SYSTEM, f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"))
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    return Answer(question, text, hits, cited)
