"""
Response Drafter Agent — synthesises a grounded, cited response
using retrieved context. Flags hallucination if no relevant context exists.
"""
from __future__ import annotations
import time
from loguru import logger
from models.schemas import PipelineState, DraftResult
from services.llm_gateway import get_llm_gateway

DRAFTER_SYSTEM = """You are a senior customer support agent drafting a response.

Rules:
1. Base your response ONLY on the provided context documents.
2. Cite sources using [doc_id] format.
3. If context is insufficient, set hallucination_flag to true and explain what info is missing.
4. Keep tone professional, empathetic, and actionable.
5. Provide step-by-step resolution when applicable.

Return ONLY valid JSON:
{
    "response_text": "your drafted response",
    "citations": ["doc_id_1", "doc_id_2"],
    "confidence": float 0.0-1.0,
    "hallucination_flag": true/false,
    "tone": "professional"
}"""

DRAFTER_USER = """Original Ticket:
{ticket_text}

Triage: {category} / {urgency} / sentiment={sentiment}

Retrieved Context:
{context}

---
Draft a grounded response. Return only JSON."""


async def drafter_agent(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    logger.info(f"[Drafter] Processing ticket {state.ticket.id}")
    state.current_agent = "drafter"
    gateway = get_llm_gateway()

    # Build context from retrieved docs
    context_parts = []
    if state.retrieval and state.retrieval.documents:
        for doc in state.retrieval.documents:
            context_parts.append(f"[{doc.doc_id}] (score={doc.score:.3f}): {doc.text[:500]}")
    context_str = "\n\n".join(context_parts) if context_parts else "NO RELEVANT CONTEXT FOUND."

    user_msg = DRAFTER_USER.format(
        ticket_text=state.ticket.text,
        category=state.triage.category.value if state.triage else "unknown",
        urgency=state.triage.urgency.value if state.triage else "unknown",
        sentiment=f"{state.triage.sentiment_score:+.2f}" if state.triage else "0",
        context=context_str,
    )

    try:
        result = await gateway.complete_json(
            messages=[{"role": "system", "content": DRAFTER_SYSTEM}, {"role": "user", "content": user_msg}],
            temperature=0.3, max_tokens=1024,
        )
        p = result.get("parsed", {})
        state.draft = DraftResult(
            response_text=p.get("response_text", "Unable to generate response."),
            citations=p.get("citations", []),
            confidence=float(p.get("confidence", 0.0)),
            hallucination_flag=bool(p.get("hallucination_flag", True)),
            tone=p.get("tone", "professional"),
        )
        if state.draft.hallucination_flag:
            logger.warning(f"[Drafter] Hallucination flag raised for ticket {state.ticket.id}")
        state.latency_ms["drafter"] = (time.perf_counter() - start) * 1000
        logger.info(f"[Drafter] ✓ conf={state.draft.confidence:.2f} "
                     f"halluc={state.draft.hallucination_flag} [{state.latency_ms['drafter']:.0f}ms]")
    except Exception as e:
        logger.error(f"[Drafter] Failed: {e}")
        state.error = f"Drafter failed: {e}"
        state.draft = DraftResult(response_text=f"Draft generation error: {e}",
            hallucination_flag=True, confidence=0.0)
        state.latency_ms["drafter"] = (time.perf_counter() - start) * 1000
    return state
