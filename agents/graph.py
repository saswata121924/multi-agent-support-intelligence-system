"""
LangGraph Pipeline — orchestrates the 4-agent pipeline with typed state.
Implements conditional routing, error handling, and retry logic.
"""
from __future__ import annotations
import time
from datetime import datetime
from typing import Any, TypedDict
from loguru import logger

from models.schemas import PipelineState, SupportTicket
from agents.triage_agent import triage_agent
from agents.retrieval_agent import retrieval_agent
from agents.drafter_agent import drafter_agent
from agents.eval_agent import eval_agent


class GraphState(TypedDict):
    """LangGraph-compatible state wrapper."""
    pipeline: PipelineState


# ── Node functions (adapt PipelineState ↔ GraphState) ────

async def triage_node(state: GraphState) -> GraphState:
    state["pipeline"] = await triage_agent(state["pipeline"])
    return state

async def retrieval_node(state: GraphState) -> GraphState:
    state["pipeline"] = await retrieval_agent(state["pipeline"])
    return state

async def drafter_node(state: GraphState) -> GraphState:
    state["pipeline"] = await drafter_agent(state["pipeline"])
    return state

async def eval_node(state: GraphState) -> GraphState:
    state["pipeline"] = await eval_agent(state["pipeline"])
    state["pipeline"].completed_at = datetime.utcnow()
    return state


# ── Conditional edges ────────────────────────────────────

def should_continue_after_triage(state: GraphState) -> str:
    """Route based on triage confidence."""
    pipeline = state["pipeline"]
    if pipeline.error:
        return "end"
    if pipeline.triage and pipeline.triage.confidence < 0.3:
        logger.warning("[Graph] Confidence too low — ending pipeline")
        return "end"
    return "retrieval"

def should_continue_after_draft(state: GraphState) -> str:
    """Always evaluate — but log if hallucination flagged."""
    pipeline = state["pipeline"]
    if pipeline.error:
        return "end"
    return "eval"


def build_graph():
    """Construct the LangGraph state graph."""
    try:
        from langgraph.graph import StateGraph, END
        graph = StateGraph(GraphState)

        graph.add_node("triage", triage_node)
        graph.add_node("retrieval", retrieval_node)
        graph.add_node("drafter", drafter_node)
        graph.add_node("eval", eval_node)

        graph.set_entry_point("triage")
        graph.add_conditional_edges("triage", should_continue_after_triage,
                                     {"retrieval": "retrieval", "end": END})
        graph.add_edge("retrieval", "drafter")
        graph.add_conditional_edges("drafter", should_continue_after_draft,
                                     {"eval": "eval", "end": END})
        graph.add_edge("eval", END)

        compiled = graph.compile()
        logger.info("[Graph] LangGraph pipeline compiled successfully")
        return compiled
    except ImportError:
        logger.warning("[Graph] LangGraph not installed — using fallback sequential pipeline")
        return None


async def run_pipeline(ticket: SupportTicket) -> PipelineState:
    """Execute the full agent pipeline on a single ticket."""
    pipeline = PipelineState(ticket=ticket)
    start = time.perf_counter()
    logger.info(f"[Pipeline] ═══ Starting pipeline for ticket {ticket.id} ═══")

    compiled_graph = build_graph()

    if compiled_graph:
        initial_state: GraphState = {"pipeline": pipeline}
        result = await compiled_graph.ainvoke(initial_state)
        pipeline = result["pipeline"]
    else:
        # Fallback: run agents sequentially
        pipeline = await triage_agent(pipeline)
        if not pipeline.error:
            pipeline = await retrieval_agent(pipeline)
        if not pipeline.error:
            pipeline = await drafter_agent(pipeline)
        if not pipeline.error:
            pipeline = await eval_agent(pipeline)
        pipeline.completed_at = datetime.utcnow()

    total_ms = (time.perf_counter() - start) * 1000
    pipeline.latency_ms["total"] = total_ms

    status = "PASS" if pipeline.passed_eval else "FAIL"
    logger.info(f"[Pipeline] ═══ Completed {ticket.id} [{status}] in {total_ms:.0f}ms ═══")
    return pipeline
