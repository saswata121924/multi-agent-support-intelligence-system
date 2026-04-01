"""
FastAPI Application — REST API + SSE streaming for ticket processing.
"""
from __future__ import annotations
import asyncio
import csv
import io
import json
import time
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

from config.settings import get_settings
from models.schemas import (
    SupportTicket, TicketChannel, TicketProcessResponse,
    HealthResponse, EvalSummary, PipelineState,
)
from agents.graph import run_pipeline
from data.ingest import ingest_documents


# ── State store (in-memory) ──
_processed: dict[str, PipelineState] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting MASIS API server...")
    ingest_documents(use_sample=True)
    logger.info("Knowledge base initialised with sample data")
    yield
    logger.info("Shutting down MASIS API server")


app = FastAPI(
    title="MASIS — Multi-Agent Support Intelligence System",
    description="Agentic AI platform for intelligent customer support analysis",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request models ────────────────────────────────────────

class TicketRequest(BaseModel):
    text: str
    channel: str = "api"
    customer_id: str | None = None
    metadata: dict[str, Any] = {}


# ── Endpoints ─────────────────────────────────────────────

@app.post("/tickets/process", response_model=TicketProcessResponse)
async def process_ticket(req: TicketRequest):
    """Submit a single ticket for processing through the full agent pipeline."""
    ticket = SupportTicket(
        text=req.text,
        channel=TicketChannel(req.channel) if req.channel in TicketChannel.__members__.values() else TicketChannel.API,
        customer_id=req.customer_id,
        metadata=req.metadata,
    )
    pipeline = await run_pipeline(ticket)
    _processed[ticket.id] = pipeline

    return TicketProcessResponse(
        ticket_id=ticket.id,
        status="completed" if pipeline.is_complete else "partial",
        triage=pipeline.triage,
        response=pipeline.draft,
        evaluation=pipeline.evaluation,
        latency_ms=pipeline.latency_ms,
        total_latency_ms=pipeline.latency_ms.get("total", 0),
    )


@app.post("/tickets/process/stream")
async def process_ticket_stream(req: TicketRequest):
    """Submit a ticket with SSE streaming — watch agents activate in real-time."""
    ticket = SupportTicket(
        text=req.text,
        channel=TicketChannel.API,
        customer_id=req.customer_id,
    )

    async def event_stream():
        pipeline = PipelineState(ticket=ticket)
        from agents.triage_agent import triage_agent
        from agents.retrieval_agent import retrieval_agent
        from agents.drafter_agent import drafter_agent
        from agents.eval_agent import eval_agent

        # Triage
        yield f"data: {json.dumps({'agent': 'triage', 'status': 'running'})}\n\n"
        pipeline = await triage_agent(pipeline)
        yield f"data: {json.dumps({'agent': 'triage', 'status': 'done', 'result': pipeline.triage.model_dump() if pipeline.triage else None})}\n\n"

        # Retrieval
        yield f"data: {json.dumps({'agent': 'retrieval', 'status': 'running'})}\n\n"
        pipeline = await retrieval_agent(pipeline)
        yield f"data: {json.dumps({'agent': 'retrieval', 'status': 'done', 'result': {'doc_count': len(pipeline.retrieval.documents) if pipeline.retrieval else 0}})}\n\n"

        # Drafter
        yield f"data: {json.dumps({'agent': 'drafter', 'status': 'running'})}\n\n"
        pipeline = await drafter_agent(pipeline)
        yield f"data: {json.dumps({'agent': 'drafter', 'status': 'done', 'result': pipeline.draft.model_dump() if pipeline.draft else None})}\n\n"

        # Eval
        yield f"data: {json.dumps({'agent': 'eval', 'status': 'running'})}\n\n"
        pipeline = await eval_agent(pipeline)
        pipeline.completed_at = datetime.utcnow()
        yield f"data: {json.dumps({'agent': 'eval', 'status': 'done', 'result': pipeline.evaluation.model_dump() if pipeline.evaluation else None})}\n\n"

        _processed[ticket.id] = pipeline
        yield f"data: {json.dumps({'agent': 'complete', 'ticket_id': ticket.id, 'passed': pipeline.passed_eval, 'latency_ms': pipeline.latency_ms})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/tickets/batch")
async def process_batch(file: UploadFile = File(...)):
    """Submit a CSV batch for processing."""
    content = await file.read()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8")))
    tickets = []
    for row in reader:
        text = row.get("text", row.get("content", row.get("message", "")))
        if text:
            tickets.append(SupportTicket(text=text, channel=TicketChannel.API))

    if not tickets:
        raise HTTPException(400, "No valid tickets found in CSV")

    results = []
    for ticket in tickets:
        pipeline = await run_pipeline(ticket)
        _processed[ticket.id] = pipeline
        results.append({
            "ticket_id": ticket.id,
            "category": pipeline.triage.category.value if pipeline.triage else None,
            "urgency": pipeline.triage.urgency.value if pipeline.triage else None,
            "passed": pipeline.passed_eval,
            "composite_score": pipeline.evaluation.scores.composite if pipeline.evaluation else 0,
        })

    return {"processed": len(results), "results": results}


@app.get("/tickets/{ticket_id}/trace")
async def get_trace(ticket_id: str):
    """Retrieve full agent trace and eval scorecard for a ticket."""
    if ticket_id not in _processed:
        raise HTTPException(404, f"Ticket {ticket_id} not found")
    p = _processed[ticket_id]
    return {
        "ticket": p.ticket.model_dump(),
        "triage": p.triage.model_dump() if p.triage else None,
        "retrieval": {
            "documents": [d.model_dump() for d in p.retrieval.documents] if p.retrieval else [],
            "query_used": p.retrieval.query_used if p.retrieval else "",
        },
        "draft": p.draft.model_dump() if p.draft else None,
        "evaluation": p.evaluation.model_dump() if p.evaluation else None,
        "latency_ms": p.latency_ms,
    }


@app.get("/evals/summary", response_model=EvalSummary)
async def get_eval_summary():
    """Aggregate evaluation metrics across all processed tickets."""
    if not _processed:
        return EvalSummary()

    from models.schemas import EvalScores
    totals = {"faithfulness": 0, "answer_relevancy": 0, "context_recall": 0,
              "context_precision": 0, "resolution_actionability": 0}
    passed = 0
    total_lat = 0.0
    cats: dict[str, int] = {}
    n = len(_processed)

    for p in _processed.values():
        if p.evaluation and p.evaluation.scores:
            for k in totals:
                totals[k] += getattr(p.evaluation.scores, k, 0)
            if p.evaluation.passed:
                passed += 1
        if p.triage:
            cat = p.triage.category.value
            cats[cat] = cats.get(cat, 0) + 1
        total_lat += p.latency_ms.get("total", 0)

    return EvalSummary(
        total_processed=n,
        avg_scores=EvalScores(**{k: v/n for k, v in totals.items()}) if n > 0 else EvalScores(),
        pass_rate=passed/n if n > 0 else 0,
        avg_latency_ms=total_lat/n if n > 0 else 0,
        category_distribution=cats,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check for all agent nodes and dependencies."""
    from rag.vector_store import get_vector_store
    vs = get_vector_store()
    return HealthResponse(
        status="healthy",
        agents={"triage": "ready", "retrieval": "ready", "drafter": "ready", "eval": "ready"},
        vector_store=f"chromadb ({vs.count()} docs)",
    )


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
