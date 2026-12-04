# Real Estate RAG Assistant

A retrieval-augmented question-answering app for home-buying and mortgage research. Load web
pages or PDFs; they are split into chunks and embedded into **Chroma**. Each question retrieves
the most relevant chunks and an **LLM writes an answer that cites its sources** by number.
**Streamlit** UI.

It ships with a sample knowledge base: 20 home-buying and mortgage guides from the U.S. Consumer
Financial Protection Bureau (CFPB), including the 59,000-character *Your Home Loan Toolkit*.

![App screenshot](docs/screenshot.png)

## Features

- **Any source:** paste article or PDF links, or upload PDF / text files. Main text is extracted
  with trafilatura (menus, ads and footers removed) or pypdf.
- **Hybrid retrieval:** embedding search in Chroma (all-MiniLM-L6-v2 via ONNX, no PyTorch) fused
  with BM25 keyword search by reciprocal rank fusion, so exact terms like "PMI" or "escrow" are not missed.
- **Cited, grounded answers:** the LLM sees numbered sources and must cite them (`[1]`, `[2]`);
  the app marks which sources were cited. If nothing relevant is retrieved, the LLM is not called
  and the app says it could not find the answer, instead of letting the model guess.
- **Works without a key:** you still get the most relevant passages with links.
- **Any OpenAI-compatible LLM:** Groq (`openai/gpt-oss-120b` on the free tier, default), OpenAI or local Ollama.

## Retrieval evaluation

`scripts/eval_retrieval.py` checks whether the passage that answers a question is among the
4 retrieved chunks, for 32 questions in `data/retrieval_eval.csv` (each with the exact answer
passage from the corpus). It compares 3 chunk sizes × 3 retrieval modes on 16 tuning questions,
then scores the chosen setting on the other 16.

| Setting (tuning questions) | hit@4 | MRR |
|---|---|---|
| 500 chars, dense | 0.94 | 0.79 |
| 800 chars, dense | 0.88 | 0.80 |
| 800 chars, dense + MMR | 0.81 | 0.78 |
| **800 chars, hybrid (dense + BM25)** | **0.94** | **0.82** |
| 1200 chars, hybrid | 0.94 | 0.71 |

**Held-out test questions (chosen setting): hit@4 = 94% (15 of 16), hit@1 = 63%, MRR = 0.78.**
Full results: `reports/retrieval_eval.json`.

To be transparent about the process: the first version compared only dense and dense + MMR; its
chosen setting scored hit@4 = 69% on the test questions. Hybrid search was then added as a
candidate and selected on the *tuning* questions, but the test questions had been seen once
before, and 16 questions is a small sample. Treat the numbers as indicative.

## Answer test (with an LLM)

`scripts/eval_answers.py` (run by the manual *LLM answer evaluation* workflow, which uses the
`GROQ_API_KEY` repository secret) asks all 32 questions end to end with `openai/gpt-oss-120b` on Groq:

- 32 of 32 answers cite at least one numbered source
- 0 of 32 replied "couldn't find that"
- for 30 of 32 the retrieved chunks contained the exact answer passage

Every answer and its citations: `reports/answer_eval.json`. This checks citations and evidence,
not a human grading of each answer.

## How it works

```
web page / PDF ─► extract text ─► recursive chunking (800 chars, 133 overlap) ─► MiniLM embeddings ─► Chroma
                                                                                └► BM25 keyword index
question ─► dense top-20 + BM25 top-20 ─► reciprocal rank fusion ─► top 4 chunks
         ─► prompt with numbered sources ─► LLM answer with [n] citations
```

Details in [docs/methodology.md](docs/methodology.md).

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...        # free at https://console.groq.com (optional)
streamlit run streamlit_app.py
```

On Streamlit Community Cloud, add `GROQ_API_KEY` to the app's secrets.

```bash
pip install -r requirements-dev.txt
pytest -q                          # 15 tests, no key needed (a scripted fake LLM is used)
python scripts/eval_retrieval.py   # re-run the retrieval comparison
python scripts/build_corpus.py     # re-download the sample sources in data/sources.txt
```

The sample corpus can also be refreshed from GitHub with the *Refresh sample corpus* workflow.

## Project layout

```
src/estate_rag/
  ingest.py    load URLs / PDFs / text, clean, chunk
  store.py     Chroma store, BM25, hybrid fusion, MMR
  rag.py       retrieval + cited answer
  llm.py       OpenAI-compatible client
  settings.py  retrieval settings chosen by the evaluation
data/
  sources.txt            sample source URLs
  corpus/                extracted text of the sample sources (JSON)
  retrieval_eval.csv     evaluation questions with answer passages
scripts/       build_corpus.py, eval_retrieval.py
```

## Data and licence

The sample documents are works of the U.S. federal government (CFPB) and are in the public domain
in the United States; each JSON file keeps its source URL. This tool is for research and
learning, not financial advice. Code: MIT.
