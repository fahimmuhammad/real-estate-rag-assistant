"""Compare chunk sizes and retrieval modes (dense, dense + MMR, hybrid dense + BM25) on a tuning half of the question set, then score the chosen
setting once on the test half. A retrieval is a hit when a returned chunk contains the passage
that answers the question (data/retrieval_eval.csv). No LLM needed.

Usage: python scripts/eval_retrieval.py
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estate_rag.config import CORPUS_DIR  # noqa: E402
from estate_rag.ingest import load_corpus  # noqa: E402
from estate_rag.store import VectorStore  # noqa: E402

K = 4


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def score(store: VectorStore, df: pd.DataFrame, mode: str) -> dict:
    ranks = []
    for q, phrase in zip(df["question"], df["answer_phrase"], strict=True):
        hits = store.search(q, k=K, mmr=mode == "dense+mmr", hybrid=mode == "hybrid")
        rank = next((i for i, h in enumerate(hits, 1) if norm(phrase) in norm(h.text)), None)
        ranks.append(rank)
    n = len(ranks)
    return {
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit@{K}": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "retrieval_eval.csv")
    tune, test = df.iloc[::2], df.iloc[1::2]
    docs = load_corpus(CORPUS_DIR)
    results, stores = [], {}
    for size, mode in product([500, 800, 1200], ["dense", "dense+mmr", "hybrid"]):
        if size not in stores:
            stores[size] = VectorStore(collection=f"eval_{size}")
            n_chunks = stores[size].add_documents(docs, size=size, overlap=size // 6)
        s = score(stores[size], tune, mode)
        results.append({"chunk_size": size, "overlap": size // 6, "mode": mode, "chunks": stores[size].count(), **s})
        print(results[-1])
    best = max(results, key=lambda r: (r[f"hit@{K}"], r["mrr"]))
    test_scores = score(stores[best["chunk_size"]], test, best["mode"])
    report = {
        "documents": len(docs),
        "k": K,
        "tune_questions": len(tune),
        "test_questions": len(test),
        "tuning_results": results,
        "chosen": {k: best[k] for k in ("chunk_size", "overlap", "mode")},
        "test": test_scores,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "retrieval_eval.json").write_text(json.dumps(report, indent=2))
    (ROOT / "data" / "retrieval_config.json").write_text(json.dumps({**report["chosen"], "k": K}, indent=1))
    print("chosen", report["chosen"], "test", test_scores)
    del n_chunks


if __name__ == "__main__":
    main()
