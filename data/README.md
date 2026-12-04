# Data

- `sources.txt`: URLs of the sample documents (U.S. CFPB, public domain).
- `corpus/`: extracted text of each source as JSON (`source`, `title`, `text`), made by `scripts/build_corpus.py`.
- `retrieval_eval.csv`: 32 evaluation questions, each with a passage from the corpus that answers it.
- `retrieval_config.json`: chunk size, overlap, retrieval mode and k chosen by `scripts/eval_retrieval.py`.
