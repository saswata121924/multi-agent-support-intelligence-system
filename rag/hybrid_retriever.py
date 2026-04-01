"""
Hybrid Retriever — combines dense (ChromaDB) + sparse (BM25) via
Reciprocal Rank Fusion (RRF), then re-ranks with cross-encoder.
"""
from __future__ import annotations
from typing import Any
from loguru import logger
from rag.vector_store import get_vector_store
from rag.bm25_retriever import get_bm25_retriever


def reciprocal_rank_fusion(
    results_lists: list[list[dict[str, Any]]], k: int = 60
) -> list[dict[str, Any]]:
    """Merge multiple ranked lists using RRF with k=60."""
    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}
    for results in results_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
            if doc_id not in docs:
                docs[doc_id] = doc
    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [
        {**docs[did], "score": scores[did]}
        for did in sorted_ids
    ]


def cross_encoder_rerank(query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """Re-rank using cross-encoder. Falls back to score-based ranking if model unavailable."""
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
        pairs = [(query, doc["text"][:512]) for doc in documents]
        ce_scores = model.predict(pairs)
        for i, doc in enumerate(documents):
            doc["ce_score"] = float(ce_scores[i])
        documents.sort(key=lambda x: x.get("ce_score", 0), reverse=True)
        logger.debug(f"[Rerank] Cross-encoder reranked {len(documents)} → top {top_k}")
    except Exception as e:
        logger.warning(f"[Rerank] Cross-encoder unavailable ({e}), using RRF scores")
        documents.sort(key=lambda x: x.get("score", 0), reverse=True)
    return documents[:top_k]


class HybridRetriever:
    def __init__(self):
        self.vector_store = get_vector_store()
        self.bm25 = get_bm25_retriever()

    def retrieve(self, query: str, top_k: int = 5, dense_k: int = 20, sparse_k: int = 20) -> list[dict[str, Any]]:
        """Full hybrid retrieval: dense + sparse → RRF → cross-encoder rerank."""
        dense_results = self.vector_store.query(query, n_results=dense_k)
        sparse_results = self.bm25.query(query, n_results=sparse_k)
        logger.debug(f"[Hybrid] Dense: {len(dense_results)}, Sparse: {len(sparse_results)}")

        fused = reciprocal_rank_fusion([dense_results, sparse_results])
        logger.debug(f"[Hybrid] After RRF fusion: {len(fused)} candidates")

        reranked = cross_encoder_rerank(query, fused, top_k=top_k)
        logger.info(f"[Hybrid] Final top-{top_k}: {[d['doc_id'] for d in reranked]}")
        return reranked


_retriever: HybridRetriever | None = None

def get_hybrid_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
