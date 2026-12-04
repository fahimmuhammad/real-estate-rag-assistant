import pytest


class FakeLLM:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def complete(self, system, user, temperature=0.0):
        self.calls.append({"system": system, "user": user})
        return self.replies.pop(0) if self.replies else "ok"


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture(scope="session")
def sample_store():
    from estate_rag.config import CORPUS_DIR
    from estate_rag.ingest import load_corpus
    from estate_rag.settings import retrieval_config
    from estate_rag.store import VectorStore

    cfg = retrieval_config()
    store = VectorStore(collection="test_sample")
    store.add_documents(load_corpus(CORPUS_DIR), cfg["chunk_size"], cfg["overlap"])
    return store
