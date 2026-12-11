"""Tests for splitting and search. No API key and no internet needed."""

from pathlib import Path

import rag

DOCS = Path(__file__).resolve().parent.parent / "docs"

SAMPLE = """# Test Handbook

*A fictional note.*

## Hours

Open 9 to 5.

## Prices

""" + "\n\n".join(["word " * 60] * 4)


def fake_embedding(text: str) -> list[float]:
    """A stand-in for Google's embeddings: count a few key words."""
    words = ["puncture", "deposit", "holiday", "dog", "tour"]
    return [float(text.lower().count(word)) for word in words]


def test_splits_at_headings_and_keeps_the_title():
    passages = rag.split_document(SAMPLE)
    assert passages[0] == rag.Passage("Test Handbook", "Hours", "Open 9 to 5.")
    assert all(p.document == "Test Handbook" for p in passages)


def test_long_sections_are_split():
    prices = [p for p in rag.split_document(SAMPLE, max_words=150) if p.section == "Prices"]
    assert len(prices) == 2
    assert all(len(p.text.split()) <= 150 for p in prices)


def test_sample_documents_load():
    passages = rag.load_passages(DOCS)
    assert {p.document for p in passages} == {
        "Customer FAQ",
        "Employee Handbook",
        "Rental and Returns Policy",
    }
    assert all("fictional sample" not in p.text for p in passages)


def test_top_matches_orders_by_similarity():
    vectors = [[0, 1], [1, 0], [1, 1], [-1, 0]]
    result = rag.top_matches([1, 0], vectors, k=3)
    assert [index for index, _ in result] == [1, 2, 0]
    assert result[0][1] == 1.0


def test_top_matches_returns_four_by_default():
    assert len(rag.top_matches([1, 0], [[1, 0]] * 10)) == 4


def test_empty_vector_does_not_crash():
    assert rag.top_matches([0, 0], [[1, 0]], k=1) == [(0, 0.0)]


def test_retrieval_finds_the_right_passage():
    passages = rag.load_passages(DOCS)
    vectors = [fake_embedding(p.text) for p in passages]
    best, _ = rag.top_matches(fake_embedding("puncture"), vectors, k=1)[0]
    assert passages[best].section == "Damage and Repairs"
