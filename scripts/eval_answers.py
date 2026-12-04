"""End-to-end check of LLM answers on the 32 evaluation questions.

For each question: retrieve, ask the LLM, and record whether the answer cites a source and
whether the retrieved chunks contained the answer passage. Writes reports/answer_eval.json.
Needs an LLM key, e.g.  GROQ_API_KEY=... python scripts/eval_answers.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estate_rag.config import CORPUS_DIR, LLMSettings  # noqa: E402
from estate_rag.ingest import load_corpus  # noqa: E402
from estate_rag.llm import OpenAICompatibleLLM  # noqa: E402
from estate_rag.rag import NOT_FOUND, answer  # noqa: E402
from estate_rag.settings import retrieval_config  # noqa: E402
from estate_rag.store import VectorStore  # noqa: E402


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def main():
    llm = OpenAICompatibleLLM(LLMSettings.from_env())
    cfg = retrieval_config()
    store = VectorStore(collection="answer_eval")
    store.add_documents(load_corpus(CORPUS_DIR), cfg["chunk_size"], cfg["overlap"])
    cases = pd.read_csv(ROOT / "data" / "retrieval_eval.csv")
    rows = []
    for q, phrase in zip(cases["question"], cases["answer_phrase"], strict=True):
        res = answer(q, store, llm)
        evidence = any(norm(phrase) in norm(h.text) for h in res.hits)
        rows.append({"question": q, "answer": res.text, "cited_sources": res.cited,
                     "evidence_retrieved": evidence, "said_not_found": res.text.strip() == NOT_FOUND})  # fmt: skip
        print(f"{'✓' if res.cited else '·'} {q}\n   {res.text[:200]}\n", flush=True)
        time.sleep(2)  # stay under free-tier rate limits
    n = len(rows)
    report = {
        "model": llm.settings.model,
        "questions": n,
        "answers_with_citations": sum(bool(r["cited_sources"]) for r in rows),
        "answers_not_found": sum(r["said_not_found"] for r in rows),
        "evidence_retrieved": sum(r["evidence_retrieved"] for r in rows),
        "cases": rows,
    }
    (ROOT / "reports" / "answer_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print({k: v for k, v in report.items() if k != "cases"})


if __name__ == "__main__":
    main()
