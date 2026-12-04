"""Load documents (web pages, PDFs, text) and split them into overlapping chunks."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

USER_AGENT = "Mozilla/5.0 (compatible; RealEstateRAG/1.0; research tool)"


@dataclass
class Document:
    source: str  # URL or file name
    title: str
    text: str


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    title: str
    position: int


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub("\ufffd+", " ", text)  # undecodable glyphs, e.g. dotted leaders in PDF contents pages
    text = re.sub(r"\.{4,}", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def load_url(url: str, timeout: int = 20) -> Document:
    """Download a web page and keep only the main article text (trafilatura)."""
    import trafilatura

    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    if "pdf" in r.headers.get("content-type", "") or url.lower().endswith(".pdf"):
        return load_pdf(io.BytesIO(r.content), url)
    text = trafilatura.extract(r.text, include_tables=True, include_comments=False, favor_recall=True) or ""
    meta = trafilatura.extract_metadata(r.text)
    title = (meta.title if meta and meta.title else url).strip()
    if len(text) < 200:
        raise ValueError(f"Could not extract enough text from {url}")
    return Document(url, title, clean_text(text))


def load_pdf(file, name: str) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(file)
    pages = [p.extract_text() or "" for p in reader.pages]
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else Path(name).stem).strip()
    return Document(name, title, clean_text("\n\n".join(pages)))


def load_text(data: bytes | str, name: str) -> Document:
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return Document(name, Path(name).stem, clean_text(text))


_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Recursive split: try paragraph breaks first, then lines, sentences, words."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep in text:
            parts, out, buf = text.split(sep), [], ""
            for p in parts:
                piece = p + sep if sep.strip() in ".?!;," else p
                if len(piece) > size:
                    if buf:
                        out.append(buf)
                        buf = ""
                    out.extend(_split(piece, size, seps[i + 1 :]))
                elif len(buf) + len(piece) + (len(sep) if sep.isspace() else 0) <= size:
                    buf = f"{buf}{sep}{piece}" if buf and sep.isspace() else buf + piece
                else:
                    out.append(buf)
                    buf = piece
            if buf:
                out.append(buf)
            return [o.strip() for o in out if o.strip()]
    return [text[j : j + size] for j in range(0, len(text), size)]


def chunk_document(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split into pieces of at most `size` characters; each piece starts with the last
    `overlap` characters of the previous one so sentences cut at a boundary keep context."""
    pieces = _split(doc.text, size - overlap, _SEPARATORS)
    chunks = []
    for i, p in enumerate(pieces):
        if i and overlap:
            tail = pieces[i - 1][-overlap:]
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            p = f"{tail} {p}"
        cid = hashlib.sha1(f"{doc.source}|{i}|{p}".encode()).hexdigest()[:16]
        chunks.append(Chunk(cid, p, doc.source, doc.title, i))
    return chunks


def save_corpus(docs: list[Document], folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for d in docs:
        slug = re.sub(r"[^a-z0-9]+", "-", d.source.lower().split("://")[-1]).strip("-")[:80]
        (folder / f"{slug}.json").write_text(json.dumps(asdict(d), indent=1, ensure_ascii=False))


def load_corpus(folder: str | Path) -> list[Document]:
    return [Document(**json.loads(p.read_text())) for p in sorted(Path(folder).glob("*.json"))]
