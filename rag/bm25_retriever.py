"""BM25 Sparse Retriever — keyword-based retrieval for hybrid search."""
from __future__ import annotations
import re
from typing import Any
from rank_bm25 import BM25Okapi
from loguru import logger


class BM25Retriever:
    def __init__(self):
        self.corpus: list[dict[str, Any]] = []
        self.bm25: BM25Okapi | None = None
        self._tokenized: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\w+', text.lower())

    def index(self, documents: list[dict[str, Any]]):
        """Index documents for BM25 search. Each doc: {doc_id, text, metadata}."""
        self.corpus = documents
        self._tokenized = [self._tokenize(d["text"]) for d in documents]
        self.bm25 = BM25Okapi(self._tokenized)
        logger.info(f"[BM25] Indexed {len(documents)} documents")

    def query(self, query_text: str, n_results: int = 20) -> list[dict[str, Any]]:
        if self.bm25 is None:
            return []
        tokenized_query = self._tokenize(query_text)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_results]
        results = []
        for i in top_indices:
            if scores[i] > 0:
                results.append({
                    "doc_id": self.corpus[i].get("doc_id", str(i)),
                    "text": self.corpus[i]["text"],
                    "score": float(scores[i]),
                    "metadata": self.corpus[i].get("metadata", {}),
                })
        return results


_bm25: BM25Retriever | None = None

def get_bm25_retriever() -> BM25Retriever:
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Retriever()
    return _bm25
