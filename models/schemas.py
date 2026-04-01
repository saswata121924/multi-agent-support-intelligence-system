"""
MASIS Domain Models — Pydantic schemas for typed state passing between agents.
Every agent transition uses these models, making the pipeline fully inspectable.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════
# Enums
# ═══════════════════════════════════════════════════════════

class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    RETURNS = "returns"
    ACCOUNT = "account"
    SHIPPING = "shipping"
    PRODUCT_INFO = "product_info"
    CANCELLATION = "cancellation"
    FEEDBACK = "feedback"
    OTHER = "other"


class UrgencyLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class TicketChannel(str, Enum):
    EMAIL = "email"
    CHAT = "chat"
    PHONE = "phone"
    SOCIAL = "social"
    API = "api"


# ═══════════════════════════════════════════════════════════
# Input Models
# ═══════════════════════════════════════════════════════════

class SupportTicket(BaseModel):
    """Raw incoming support ticket."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str
    channel: TicketChannel = TicketChannel.API
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    customer_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ═══════════════════════════════════════════════════════════
# Agent Output Models
# ═══════════════════════════════════════════════════════════

class TriageResult(BaseModel):
    """Output of the Triage Agent."""
    category: TicketCategory
    urgency: UrgencyLevel
    sentiment_score: float = Field(ge=-1.0, le=1.0, description="−1 negative → +1 positive")
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class RetrievedDocument(BaseModel):
    """A single document retrieved from the vector store."""
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Output of the RAG Retrieval Agent."""
    documents: list[RetrievedDocument] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    query_used: str = ""
    retrieval_method: str = "hybrid"


class DraftResult(BaseModel):
    """Output of the Response Drafter Agent."""
    response_text: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    hallucination_flag: bool = False
    tone: str = "professional"


class EvalScores(BaseModel):
    """RAGAS + custom evaluation metrics."""
    faithfulness: float = Field(ge=0.0, le=1.0, default=0.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0, default=0.0)
    context_recall: float = Field(ge=0.0, le=1.0, default=0.0)
    context_precision: float = Field(ge=0.0, le=1.0, default=0.0)
    resolution_actionability: float = Field(ge=0.0, le=1.0, default=0.0)

    @property
    def composite(self) -> float:
        weights = {
            "faithfulness": 0.30,
            "answer_relevancy": 0.25,
            "context_recall": 0.20,
            "context_precision": 0.15,
            "resolution_actionability": 0.10,
        }
        return sum(getattr(self, k) * v for k, v in weights.items())


class EvalResult(BaseModel):
    """Output of the Evaluation Agent."""
    scores: EvalScores = Field(default_factory=EvalScores)
    passed: bool = False
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    reasoning: str = ""


# ═══════════════════════════════════════════════════════════
# Pipeline State (passed through LangGraph)
# ═══════════════════════════════════════════════════════════

class PipelineState(BaseModel):
    """Typed state object that flows through the LangGraph pipeline."""
    ticket: SupportTicket
    triage: TriageResult | None = None
    retrieval: RetrievalResult | None = None
    draft: DraftResult | None = None
    evaluation: EvalResult | None = None

    # Operational metadata
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    current_agent: str = "ingestion"
    error: str | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return self.evaluation is not None

    @property
    def passed_eval(self) -> bool:
        return self.evaluation is not None and self.evaluation.passed


# ═══════════════════════════════════════════════════════════
# API Response Models
# ═══════════════════════════════════════════════════════════

class TicketProcessResponse(BaseModel):
    """Full API response for a processed ticket."""
    ticket_id: str
    status: str = "completed"
    triage: TriageResult | None = None
    response: DraftResult | None = None
    evaluation: EvalResult | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


class HealthResponse(BaseModel):
    status: str = "healthy"
    agents: dict[str, str] = Field(default_factory=dict)
    vector_store: str = "unknown"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class EvalSummary(BaseModel):
    total_processed: int = 0
    avg_scores: EvalScores = Field(default_factory=EvalScores)
    pass_rate: float = 0.0
    avg_latency_ms: float = 0.0
    category_distribution: dict[str, int] = Field(default_factory=dict)
