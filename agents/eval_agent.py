"""
Evaluation Agent — scores every drafted response on 5 dimensions.
Uses LLM-as-judge for metric computation. Blocks responses below threshold.
"""
from __future__ import annotations
import time
from loguru import logger
from models.schemas import PipelineState, EvalResult, EvalScores
from services.llm_gateway import get_llm_gateway
from config.settings import get_settings

EVAL_SYSTEM = """You are a quality evaluation judge for customer support responses.

Score the response on these 5 dimensions (each 0.0 to 1.0):

1. faithfulness: Are all claims grounded in the provided context? (1.0 = fully grounded)
2. answer_relevancy: Does the response directly address the customer's question? (1.0 = perfectly relevant)
3. context_recall: How much of the answer is supported by retrieved context? (1.0 = fully supported)
4. context_precision: What fraction of the retrieved context was actually useful? (1.0 = all useful)
5. resolution_actionability: Can the customer act on this response immediately? (1.0 = fully actionable)

Return ONLY valid JSON:
{
    "faithfulness": float,
    "answer_relevancy": float,
    "context_recall": float,
    "context_precision": float,
    "resolution_actionability": float,
    "reasoning": "brief evaluation notes"
}"""

EVAL_USER = """Original Question:
{question}

Retrieved Context:
{context}

Generated Response:
{response}

Citations claimed: {citations}

Score this response. Return only JSON."""


async def eval_agent(state: PipelineState) -> PipelineState:
    start = time.perf_counter()
    logger.info(f"[Eval] Processing ticket {state.ticket.id}")
    state.current_agent = "eval"
    settings = get_settings()
    gateway = get_llm_gateway()

    context_str = ""
    if state.retrieval and state.retrieval.documents:
        context_str = "\n".join(f"[{d.doc_id}]: {d.text[:300]}" for d in state.retrieval.documents)

    user_msg = EVAL_USER.format(
        question=state.ticket.text,
        context=context_str or "NO CONTEXT",
        response=state.draft.response_text if state.draft else "NO RESPONSE",
        citations=", ".join(state.draft.citations) if state.draft else "none",
    )

    try:
        result = await gateway.complete_json(
            messages=[{"role": "system", "content": EVAL_SYSTEM}, {"role": "user", "content": user_msg}],
            temperature=0.1, max_tokens=512,
        )
        p = result.get("parsed", {})
        scores = EvalScores(
            faithfulness=float(p.get("faithfulness", 0.0)),
            answer_relevancy=float(p.get("answer_relevancy", 0.0)),
            context_recall=float(p.get("context_recall", 0.0)),
            context_precision=float(p.get("context_precision", 0.0)),
            resolution_actionability=float(p.get("resolution_actionability", 0.0)),
        )
        passed = scores.composite >= settings.eval_threshold
        state.evaluation = EvalResult(
            scores=scores, passed=passed, reasoning=p.get("reasoning", ""),
        )
        state.latency_ms["eval"] = (time.perf_counter() - start) * 1000

        status = "PASS ✓" if passed else "FAIL ✗"
        logger.info(f"[Eval] {status} composite={scores.composite:.3f} "
                     f"threshold={settings.eval_threshold} [{state.latency_ms['eval']:.0f}ms]")
        if not passed:
            logger.warning(f"[Eval] Response blocked — below quality threshold")

    except Exception as e:
        logger.error(f"[Eval] Failed: {e}")
        state.error = f"Eval failed: {e}"
        state.evaluation = EvalResult(scores=EvalScores(), passed=False, reasoning=f"Eval error: {e}")
        state.latency_ms["eval"] = (time.perf_counter() - start) * 1000

    return state
