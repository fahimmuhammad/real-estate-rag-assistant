"""Retrieval settings chosen by scripts/eval_retrieval.py (data/retrieval_config.json)."""

from __future__ import annotations

import json

from .config import ROOT

_PATH = ROOT / "data" / "retrieval_config.json"
_DEFAULT = {"chunk_size": 800, "overlap": 133, "mode": "hybrid", "k": 4}


def retrieval_config() -> dict:
    return {**_DEFAULT, **(json.loads(_PATH.read_text()) if _PATH.exists() else {})}
