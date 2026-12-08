"""Real-estate research assistant: ask questions about home-buying and mortgage documents.

Load web pages or PDFs, they are chunked and embedded into Chroma; each question retrieves the
most relevant chunks (hybrid embedding + keyword search) and an LLM writes a cited answer.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from estate_rag.config import CORPUS_DIR, PROVIDERS, LLMSettings  # noqa: E402
from estate_rag.ingest import chunk_document, load_corpus, load_pdf, load_text, load_url  # noqa: E402
from estate_rag.llm import OpenAICompatibleLLM  # noqa: E402
from estate_rag.rag import NOT_FOUND, answer, retrieve  # noqa: E402
from estate_rag.settings import retrieval_config  # noqa: E402
from estate_rag.store import VectorStore, embedding_function  # noqa: E402

st.set_page_config(page_title="Real Estate RAG Assistant", page_icon="🏠", layout="wide")
CFG = retrieval_config()
EXAMPLES = [
    "When can I stop paying PMI?",
    "What should I check on my Closing Disclosure?",
    "What can I do if I can't pay my mortgage?",
    "Why did my monthly mortgage payment go up?",
]


@st.cache_resource(show_spinner="Embedding the sample corpus (first run only)…")
def sample_chunks():
    """Chunk and embed the bundled corpus once per server process."""
    chunks = [c for d in load_corpus(CORPUS_DIR) for c in chunk_document(d, CFG["chunk_size"], CFG["overlap"])]
    emb = np.asarray(embedding_function()([c.text for c in chunks]), dtype=np.float32)
    return chunks, emb


def secret(name: str) -> str | None:
    try:
        return st.secrets.get(name)
    except Exception:
        return os.environ.get(name)


def new_store(with_sample: bool) -> VectorStore:
    store = VectorStore(collection=f"session_{uuid.uuid4().hex[:12]}")
    if with_sample:
        chunks, emb = sample_chunks()
        store.add_chunks(chunks, embeddings=emb)
    return store


if "store" not in st.session_state:
    st.session_state.store = new_store(with_sample=True)
store: VectorStore = st.session_state.store

with st.sidebar:
    st.title("🏠 Real Estate RAG")
    st.caption("Chroma · hybrid retrieval · cited LLM answers")
    provider = st.selectbox("LLM provider", list(PROVIDERS))
    cfg = LLMSettings.from_env(provider)
    env_name = PROVIDERS[provider]["env"]
    app_key = secret(env_name)  # server-side only: never sent to the browser
    typed_key = st.text_input(
        f"API key ({env_name})", value="", type="password",
        placeholder="Using the app's own key" if app_key else "Paste your key",
        help="Optional. Leave empty to use the app's key. A key you type is used only for this session.",
    )  # fmt: skip
    key = typed_key or app_key
    model = st.text_input("Model", value=cfg.model)
    llm = None
    if key or provider.startswith("Ollama"):
        try:
            llm = OpenAICompatibleLLM(LLMSettings(cfg.base_url, model, key or None))
        except ValueError as err:
            st.error(str(err))
    if llm is None:
        st.info("No key: you'll see the retrieved passages, but no written answer.")

    st.divider()
    st.subheader("Sources")
    urls = st.text_area("Add web pages or PDF links (one per line)", placeholder="https://…")
    files = st.file_uploader("…or upload PDF / text files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Add to knowledge base", type="primary", width="stretch"):
        docs, errors = [], []
        for u in [u.strip() for u in urls.splitlines() if u.strip()]:
            try:
                docs.append(load_url(u))
            except Exception as err:
                errors.append(f"{u}: {err}")
        for f in files or []:
            try:
                docs.append(load_pdf(f, f.name) if f.name.lower().endswith(".pdf") else load_text(f.getvalue(), f.name))
            except Exception as err:
                errors.append(f"{f.name}: {err}")
        with st.spinner("Chunking and embedding…"):
            n = store.add_documents(docs, CFG["chunk_size"], CFG["overlap"])
        if docs:
            st.success(f"Added {len(docs)} document(s), {n} chunks.")
        for e in errors:
            st.warning(e)
    c1, c2 = st.columns(2)
    if c1.button("Reset sample", width="stretch"):
        st.session_state.store = store = new_store(with_sample=True)
    if c2.button("Clear all", width="stretch"):
        st.session_state.store = store = new_store(with_sample=False)
    srcs = store.sources()
    st.caption(f"{len(srcs)} sources · {store.count()} chunks")
    with st.expander("Loaded sources"):
        for s in srcs:
            st.markdown(f"- {s}")
    ev = ROOT / "reports" / "retrieval_eval.json"
    if ev.exists():
        r = json.loads(ev.read_text())
        hit = r["test"]["hit@" + str(r["k"])]
        st.caption(f"Retrieval on held-out questions: hit@{r['k']} {hit:.0%}, MRR {r['test']['mrr']:.2f}")

st.subheader("Ask a question about the loaded documents")
st.caption("Sample corpus: 20 home-buying and mortgage guides from the U.S. Consumer Financial Protection Bureau (public domain).")
cols = st.columns(len(EXAMPLES))
clicked = None
for col, ex in zip(cols, EXAMPLES, strict=True):
    if col.button(ex, width="stretch"):
        clicked = ex
question = st.text_input("Question", value=clicked or "", placeholder="e.g. What is an escrow account?")

if question:
    if store.count() == 0:
        st.warning("The knowledge base is empty. Add a source in the sidebar.")
        st.stop()
    with st.spinner("Searching…"):
        if llm is not None:
            try:
                res = answer(question, store, llm)
                hits, text, cited = res.hits, res.text, res.cited
            except Exception as err:
                hits, text, cited = retrieve(question, store), f"The language model call failed: {err}", []
        else:
            hits, text, cited = retrieve(question, store), None, []
    if text:
        st.markdown("### Answer")
        st.markdown(text)
    elif not hits:
        st.markdown(NOT_FOUND)
    if hits:
        st.markdown("### Sources" if text else "### Most relevant passages")
        for i, h in enumerate(hits, 1):
            mark = " ✅ cited" if i in cited else ""
            with st.expander(f"[{i}] {h.title} · similarity {h.similarity:.2f}{mark}", expanded=text is None and i == 1):
                st.markdown(f"[{h.source}]({h.source})" if h.source.startswith("http") else h.source)
                st.text(h.text)
