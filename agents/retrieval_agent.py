"""
RAG Retrieval Agent — given triage classification, retrieves top-k
relevant past resolutions using hybrid search (dense + BM25) with reranking.
"""
from __future__ import annotations
import time
from loguru import logger
from models.schemas import PipelineState, RetrievalResult, RetrievedDocument
from rag.hybrid_retriever import get_hybrid_retriever


def _build_retrieval_query(state: PipelineState) -> str:
    """Construct an optimised retrieval query from ticket + triage context."""
    parts = [state.ticket.text]
    if state.triage:
        parts.append(f"Category: {state.triage.category.value}")
        if state.triage.urgency.value in ("critical", "high"):
            parts.append(f"Urgency: {state.triage.urgency.value}")
    return " ".join(parts)


async def retrieval_agent(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    logger.info(f"[Retrieval] Processing ticket {state.ticket.id}")
    state.current_agent = "retrieval"

    try:
        retriever = get_hybrid_retriever()
        query = _build_retrieval_query(state)
        raw_results = retriever.retrieve(query, top_k=5)

        documents = [
            RetrievedDocument(
                doc_id=r["doc_id"],
                text=r["text"],
                score=r.get("ce_score", r.get("score", 0.0)),
                metadata=r.get("metadata", {}),
            )
            for r in raw_results
        ]

        state.retrieval = RetrievalResult(
            documents=documents,
            scores=[d.score for d in documents],
            query_used=query[:200],
            retrieval_method="hybrid_rrf_crossencoder",
        )
        state.latency_ms["retrieval"] = (time.perf_counter() - start) * 1000
        logger.info(f"[Retrieval] ✓ {len(documents)} docs retrieved [{state.latency_ms['retrieval']:.0f}ms]")

    except Exception as e:
        logger.error(f"[Retrieval] Failed: {e}")
        state.error = f"Retrieval failed: {e}"
        state.retrieval = RetrievalResult(documents=[], scores=[], query_used="", retrieval_method="failed")
        state.latency_ms["retrieval"] = (time.perf_counter() - start) * 1000

    return state
