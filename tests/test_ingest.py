import re

from estate_rag.ingest import Document, chunk_document, clean_text, load_corpus, load_text

TEXT = ("Mortgage rates rose this week. " * 30 + "\n\n" + "Escrow accounts hold tax and insurance money. " * 25).strip()


def test_chunks_respect_size_and_keep_every_word():
    chunks = chunk_document(Document("s", "t", TEXT), size=300, overlap=50)
    assert len(chunks) > 3
    assert max(len(c.text) for c in chunks) <= 300
    words = set(re.findall(r"\w+", TEXT))
    assert words <= set(re.findall(r"\w+", " ".join(c.text for c in chunks)))


def test_overlap_repeats_the_end_of_the_previous_chunk():
    chunks = chunk_document(Document("s", "t", TEXT), size=300, overlap=60)
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.text.split()[0] in prev.text


def test_chunk_ids_are_stable_and_unique():
    a = chunk_document(Document("s", "t", TEXT), 300, 50)
    b = chunk_document(Document("s", "t", TEXT), 300, 50)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_clean_text_removes_pdf_artifacts():
    assert clean_text("Promissory Note ��� 1\n\n\n\nNext.......... 2") == "Promissory Note 1\n\nNext 2"


def test_load_text_and_sample_corpus():
    assert load_text(b"hello  world", "notes.txt").title == "notes"
    docs = load_corpus("data/corpus")
    assert len(docs) == 20 and all(len(d.text) > 300 for d in docs)
    assert all(d.source.startswith("https://") for d in docs)
