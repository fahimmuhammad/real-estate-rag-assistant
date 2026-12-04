import numpy as np
import pytest

from estate_rag.rag import NOT_FOUND, answer, retrieve
from estate_rag.store import VectorStore, mmr_select, tokenize


@pytest.mark.parametrize(
    "question,phrase",
    [
        ("When is PMI cancelled automatically?", "78 percent"),
        ("How long before closing do I get the Closing Disclosure?", "three business days"),
        ("What is judicial foreclosure?", "judicial foreclosure"),
    ],
)
def test_hybrid_retrieval_finds_the_answer(sample_store, question, phrase):
    hits = sample_store.search(question, k=4, hybrid=True)
    assert any(phrase in " ".join(h.text.split()) for h in hits)


def test_dense_and_mmr_modes_return_k_distinct_chunks(sample_store):
    for kwargs in ({}, {"mmr": True}):
        hits = sample_store.search("escrow account problems", k=4, **kwargs)
        assert len(hits) == 4 and len({h.text for h in hits}) == 4


def test_mmr_prefers_diverse_items():
    rel = np.array([0.9, 0.89, 0.5])
    pair = np.array([[1, 0.99, 0.1], [0.99, 1, 0.1], [0.1, 0.1, 1]])
    assert mmr_select(rel, pair, 2, lambda_=0.5) == [0, 2]


def test_tokenize_drops_stopwords():
    assert tokenize("What is the PMI on my loan?") == ["pmi", "loan"]


def test_answer_cites_sources(sample_store, fake_llm):
    llm = fake_llm(["PMI ends automatically at 78 percent of the original value [1]. See also [9]."])
    res = answer("When does PMI end automatically?", sample_store, llm)
    assert res.cited == [1]  # [9] is not a real source number, so it is ignored
    prompt = llm.calls[0]["user"]
    assert "[1]" in prompt and "Question: When does PMI end automatically?" in prompt


def test_unrelated_question_skips_the_llm(fake_llm):
    store = VectorStore(collection="tiny")
    from estate_rag.ingest import Document

    store.add_documents([Document("x", "Cats", "Cats sleep a lot and like warm places. " * 20)])
    llm = fake_llm()
    res = answer("What is the 30-year mortgage interest rate?", store, llm, min_similarity=0.5)
    assert res.text == NOT_FOUND and not llm.calls
    assert retrieve("cats sleeping", store, min_similarity=0.0)


def test_adding_same_document_twice_does_not_duplicate():
    from estate_rag.ingest import Document

    store = VectorStore(collection="dupes")
    doc = Document("s", "t", "Down payments can be as low as 3.5 percent with some loans. " * 30)
    store.add_documents([doc])
    n = store.count()
    store.add_documents([doc])
    assert store.count() == n


def test_gpt_oss_style_citations_are_normalised():
    from estate_rag.rag import normalise_citations

    assert normalise_citations("Three days【1】 and more【2†L1-L4】.") == "Three days [1] and more [2]."
