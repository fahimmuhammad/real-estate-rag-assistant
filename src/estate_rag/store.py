"""Chroma vector store with MiniLM embeddings (ONNX, no PyTorch) and optional MMR re-ranking."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from .ingest import Chunk, Document, chunk_document


@lru_cache(maxsize=1)
def embedding_function() -> ONNXMiniLM_L6_V2:
    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[str | None, "chromadb.ClientAPI"] = {}


def get_client(path: str | None = None):
    """One Chroma client per path for the whole process.

    Chroma shares a single in-process system between clients with the same settings and
    stops it when a client is released. Creating and dropping clients from several
    Streamlit sessions at once can race (KeyError in _create_system_if_not_exists),
    so every store reuses one client that stays alive.
    """
    with _CLIENT_LOCK:
        if path not in _CLIENTS:
            _CLIENTS[path] = chromadb.PersistentClient(path) if path else chromadb.EphemeralClient()
        return _CLIENTS[path]


@dataclass
class Hit:
    text: str
    source: str
    title: str
    similarity: float


class VectorStore:
    def __init__(self, path: str | None = None, collection: str = "real_estate"):
        client = get_client(path)
        self.client = client
        self.name = collection
        self.collection = client.get_or_create_collection(
            collection, embedding_function=embedding_function(), configuration={"hnsw": {"space": "cosine"}}
        )
        self._bm25 = None  # keyword index, rebuilt lazily after documents change

    def count(self) -> int:
        return self.collection.count()

    def sources(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in metas})

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(
            self.name, embedding_function=embedding_function(), configuration={"hnsw": {"space": "cosine"}}
        )
        self._bm25 = None

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray | None = None, batch: int = 128) -> int:
        """Upsert by chunk id, so re-adding the same document does not duplicate it.
        Pass precomputed `embeddings` to skip embedding (used to reuse the sample corpus)."""
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            self.collection.upsert(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                metadatas=[{"source": c.source, "title": c.title, "position": c.position} for c in part],
                embeddings=None if embeddings is None else embeddings[i : i + batch],
            )
        self._bm25 = None
        return len(chunks)

    def add_documents(self, docs: list[Document], size: int = 800, overlap: int = 120) -> int:
        return sum(self.add_chunks(chunk_document(d, size, overlap)) for d in docs)

    def _keyword_index(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            data = self.collection.get(include=["documents", "metadatas"])
            self._bm25 = (BM25Okapi([tokenize(d) for d in data["documents"]]), data)
        return self._bm25

    def search(
        self, query: str, k: int = 4, mmr: bool = False, hybrid: bool = False, fetch_k: int = 20, lambda_: float = 0.7
    ) -> list[Hit]:
        """Top-k chunks.

        hybrid: fuse the dense (embedding) ranking with a BM25 keyword ranking by reciprocal
        rank fusion, which helps with exact terms such as "PMI" or "escrow".
        mmr (dense only): pick With MMR, pick from the top `fetch_k` by relevance minus redundancy,
        so the k chunks cover different parts of the sources instead of repeating one passage."""
        if hybrid:
            return self._hybrid(query, k, fetch_k)
        n = min(fetch_k if mmr else k, self.count())
        if n == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=n, include=["documents", "metadatas", "distances", "embeddings"])
        docs, metas = res["documents"][0], res["metadatas"][0]
        sims = 1 - np.asarray(res["distances"][0])
        order = list(range(len(docs)))
        if mmr and len(docs) > k:
            emb = np.asarray(res["embeddings"][0], dtype=np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            order = mmr_select(sims, emb @ emb.T, k, lambda_)
        return [Hit(docs[i], metas[i]["source"], metas[i]["title"], round(float(sims[i]), 4)) for i in order[:k]]


    def _hybrid(self, query: str, k: int, fetch_k: int, rrf_k: int = 60) -> list[Hit]:
        n = min(fetch_k, self.count())
        if n == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=n, include=["documents", "metadatas", "distances"])
        dense_ids = res["ids"][0]
        sim = {i: 1 - d for i, d in zip(dense_ids, res["distances"][0], strict=True)}
        bm25, data = self._keyword_index()
        kw_scores = bm25.get_scores(tokenize(query))
        kw_ids = [data["ids"][i] for i in np.argsort(-kw_scores)[:n] if kw_scores[i] > 0]
        fused: dict[str, float] = {}
        for ranking in (dense_ids, kw_ids):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1 / (rrf_k + rank + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        got = self.collection.get(ids=top, include=["documents", "metadatas", "embeddings"])
        by_id = dict(zip(got["ids"], zip(got["documents"], got["metadatas"], got["embeddings"], strict=True), strict=True))
        missing = [cid for cid in top if cid not in sim]
        if missing:  # keyword-only hits: compute their cosine similarity for display and filtering
            q = np.asarray(embedding_function()([query])[0])
            for cid in missing:
                e = np.asarray(by_id[cid][2])
                sim[cid] = float(q @ e / (np.linalg.norm(q) * np.linalg.norm(e)))
        return [Hit(by_id[c][0], by_id[c][1]["source"], by_id[c][1]["title"], round(float(sim[c]), 4)) for c in top]


_STOP = set("a an the and or of to in on for is are be can i my me do does what how when where which who why with it if your you this that at by from as".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def mmr_select(relevance: np.ndarray, pairwise: np.ndarray, k: int, lambda_: float) -> list[int]:
    chosen = [int(np.argmax(relevance))]
    while len(chosen) < min(k, len(relevance)):
        rest = [i for i in range(len(relevance)) if i not in chosen]
        score = [lambda_ * relevance[i] - (1 - lambda_) * pairwise[i, chosen].max() for i in rest]
        chosen.append(rest[int(np.argmax(score))])
    return chosen
