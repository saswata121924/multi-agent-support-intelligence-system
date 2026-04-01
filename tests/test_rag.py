"""Tests for RAG pipeline components."""
import pytest
from rag.bm25_retriever import BM25Retriever
from rag.hybrid_retriever import reciprocal_rank_fusion
from data.ingest import chunk_text


def test_chunk_text_short():
    text = "Hello world this is a test"
    chunks = chunk_text(text, chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long():
    words = ["word"] * 1000
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=512, overlap=51)
    assert len(chunks) > 1
    # Check overlap exists
    assert len(set(chunks[0].split()) & set(chunks[1].split())) > 0


def test_bm25_retriever():
    bm25 = BM25Retriever()
    docs = [
        {"doc_id": "1", "text": "billing invoice payment charge", "metadata": {}},
        {"doc_id": "2", "text": "technical error crash bug", "metadata": {}},
        {"doc_id": "3", "text": "shipping delivery tracking package", "metadata": {}},
    ]
    bm25.index(docs)
    results = bm25.query("payment billing issue", n_results=2)
    assert len(results) > 0
    assert results[0]["doc_id"] == "1"


def test_bm25_empty():
    bm25 = BM25Retriever()
    results = bm25.query("anything")
    assert results == []


def test_rrf_fusion():
    list1 = [{"doc_id": "a", "text": "t1", "score": 0.9}, {"doc_id": "b", "text": "t2", "score": 0.8}]
    list2 = [{"doc_id": "b", "text": "t2", "score": 0.95}, {"doc_id": "c", "text": "t3", "score": 0.7}]
    fused = reciprocal_rank_fusion([list1, list2])
    ids = [d["doc_id"] for d in fused]
    # "b" appears in both lists, should be ranked higher
    assert "b" in ids
    assert ids.index("b") == 0  # highest RRF score


def test_rrf_empty():
    fused = reciprocal_rank_fusion([[], []])
    assert fused == []
