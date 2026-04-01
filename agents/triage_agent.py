"""
Triage Agent — classifies tickets by category, urgency, sentiment.
Uses structured JSON output for reliable typed classification.
"""
from __future__ import annotations
import time
from loguru import logger
from models.schemas import PipelineState, TicketCategory, TriageResult, UrgencyLevel
from services.llm_gateway import get_llm_gateway

TRIAGE_SYSTEM = """You are a customer support triage specialist. Analyse the ticket and classify it.

Return ONLY valid JSON:
{
    "category": one of ["billing","technical","returns","account","shipping","product_info","cancellation","feedback","other"],
    "urgency": one of ["critical","high","medium","low"],
    "sentiment_score": float from -1.0 (very negative) to 1.0 (very positive),
    "confidence": float 0.0-1.0,
    "reasoning": "brief explanation"
}

Urgency guide:
- CRITICAL: outage, security, payment stuck, legal
- HIGH: feature broken, billing error, time-sensitive
- MEDIUM: general questions, minor issues
- LOW: feedback, general inquiry"""

TRIAGE_USER = """Ticket ID: {ticket_id}
Channel: {channel}
Timestamp: {timestamp}

--- Ticket Text ---
{text}
---

Classify this ticket. Return only JSON."""


async def triage_agent(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    logger.info(f"[Triage] Processing ticket {state.ticket.id}")
    state.current_agent = "triage"
    gateway = get_llm_gateway()

    user_msg = TRIAGE_USER.format(
        ticket_id=state.ticket.id, channel=state.ticket.channel.value,
        timestamp=state.ticket.timestamp.isoformat(), text=state.ticket.text,
    )

    try:
        result = await gateway.complete_json(
            messages=[{"role": "system", "content": TRIAGE_SYSTEM}, {"role": "user", "content": user_msg}],
            temperature=0.1, max_tokens=512,
        )
        p = result.get("parsed", {})
        triage = TriageResult(
            category=TicketCategory(p.get("category", "other")),
            urgency=UrgencyLevel(p.get("urgency", "medium")),
            sentiment_score=float(p.get("sentiment_score", 0.0)),
            confidence=float(p.get("confidence", 0.5)),
            reasoning=p.get("reasoning", ""),
        )
        if triage.confidence < 0.6:
            logger.warning(f"[Triage] Low confidence ({triage.confidence:.2f}) — would escalate in prod")
        state.triage = triage
        state.latency_ms["triage"] = (time.perf_counter() - start) * 1000
        logger.info(f"[Triage] ✓ {triage.category.value}/{triage.urgency.value} "
                     f"conf={triage.confidence:.2f} [{state.latency_ms['triage']:.0f}ms]")
    except Exception as e:
        logger.error(f"[Triage] Failed: {e}")
        state.error = f"Triage failed: {e}"
        state.triage = TriageResult(category=TicketCategory.OTHER, urgency=UrgencyLevel.MEDIUM,
            sentiment_score=0.0, confidence=0.0, reasoning=f"Error fallback: {e}")
        state.latency_ms["triage"] = (time.perf_counter() - start) * 1000
    return state
