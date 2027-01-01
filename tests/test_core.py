import pytest
from pakgov.core import Retriever, answer, chunk_page, is_relevant, metrics, rrf, tokenize

CHUNKS = [
    {"source_file": "c.pdf", "page": 1, "text": "Every citizen shall have the right to information."},
    {"source_file": "c.pdf", "page": 2, "text": "Freedom of movement is guaranteed to every citizen."},
    {"source_file": "p.pdf", "page": 1, "text": "Punishment for theft may extend to three years."},
]


def test_urdu_marks_removed():
    assert tokenize("حَق") == tokenize("حق")


def test_chunking_splits_articles():
    text = "9. Security of person. No person shall be deprived.\n10. Safeguards as to arrest and detention."
    assert len(chunk_page(text)) == 2
    with pytest.raises(ValueError):
        chunk_page("x", size=10, overlap=10)


def test_rrf_and_metrics():
    assert rrf([[1, 2], [2, 3]])[0] == 2
    assert metrics([1, None])["recall_at_k"]["1"] == 0.5


def test_wrong_page_is_not_a_hit():
    assert not is_relevant(CHUNKS[1], {"source_file": "c.pdf", "page": 1})


def test_search_and_refusal():
    r = Retriever(CHUNKS)
    ids = r.search("punishment for theft")
    assert ids[0] == 2 and answer("punishment for theft", CHUNKS, ids)
    assert r.search("quantum physics") == []
