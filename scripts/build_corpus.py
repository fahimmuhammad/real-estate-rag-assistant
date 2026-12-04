"""Download the sample sources listed in data/sources.txt into data/corpus/ (one JSON per document).

Usage: python scripts/build_corpus.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estate_rag.config import CORPUS_DIR, SOURCES_FILE  # noqa: E402
from estate_rag.ingest import load_url, save_corpus  # noqa: E402


def main():
    urls = [u.strip() for u in SOURCES_FILE.read_text().splitlines() if u.strip() and not u.startswith("#")]
    docs, failed = [], []
    for u in urls:
        try:
            d = load_url(u, timeout=60)
            docs.append(d)
            print(f"ok   {len(d.text):>7,} chars  {d.title[:70]}")
        except Exception as err:  # keep going: one dead link should not stop the build
            failed.append(u)
            print(f"FAIL {u}: {err}")
    save_corpus(docs, CORPUS_DIR)
    print(f"{len(docs)} documents saved, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
