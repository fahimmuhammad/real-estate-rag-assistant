# Methodology

## Sources and extraction

`data/sources.txt` lists 18 CFPB web pages (the *Buying a house* guide, the Loan Estimate and
Closing Disclosure explainers, and *Ask CFPB* answers about PMI, escrow, payments and
foreclosure) and 2 PDFs (*Your Home Loan Toolkit* and the *Guide to closing forms*).
`scripts/build_corpus.py` downloads them. Web pages go through trafilatura, which keeps the main
text and drops navigation; PDFs go through pypdf. Text cleaning removes undecodable glyphs and
dotted leader lines from PDF contents pages. In total: 20 documents, about 145,000 characters.

## Chunking

A recursive splitter cuts on paragraph breaks first, then lines, sentences and words, so chunks
end at natural boundaries. Each chunk starts with the last ~133 characters of the previous one,
so a sentence cut at a boundary keeps its context. Chunk IDs are a hash of source, position and
text, so adding the same document twice changes nothing. With 800-character chunks the sample
corpus gives 275 chunks.

## Retrieval

- **Dense:** all-MiniLM-L6-v2 sentence embeddings (run with ONNX Runtime through Chroma's
  built-in embedding function), cosine similarity in Chroma.
- **Dense + MMR:** maximal marginal relevance re-ranks the top 20 to reduce near-duplicate chunks.
- **Hybrid:** the dense top 20 and the BM25 top 20 are merged with reciprocal rank fusion
  (score = Σ 1/(60 + rank)). BM25 catches exact terms and acronyms that a small embedding
  model can blur, for example "PMI" or "Closing Disclosure".

The setting is chosen by `scripts/eval_retrieval.py` and saved to `data/retrieval_config.json`,
which the app reads.

### Evaluation design

Each of the 32 questions has an *answer passage*: a short string copied from the corpus that
answers it. A retrieval counts as a hit when one of the top-4 chunks contains that passage
(whitespace-normalised). This tests whether the LLM would have the evidence it needs, without
needing an LLM to grade. The questions are split into 16 for tuning and 16 for testing.

## Answer generation

The top chunks become numbered sources in the prompt, each with its title and URL. The system
prompt tells the model to use only these sources, cite every fact as `[n]`, and use a fixed
sentence when the answer is not there. Chunks below 0.2 cosine similarity are dropped, and if
none remain the LLM is not called at all. Citation numbers in the answer are parsed and checked
against the real number of sources, so the app only marks sources that exist.

## Limits

- The evaluation is small (16 test questions) and measures retrieval, not answer quality.
- MiniLM is a small, fast embedding model; a larger model would likely retrieve better at a higher cost.
- The sample corpus is U.S.-specific. Load your own sources for other markets.
