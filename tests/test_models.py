"""Tests for Pydantic domain models."""
import pytest
from models.schemas import (
    SupportTicket, TriageResult, RetrievalResult, RetrievedDocument,
    DraftResult, EvalScores, EvalResult, PipelineState,
    TicketCategory, UrgencyLevel, TicketChannel,
)


def test_support_ticket_defaults():
    t = SupportTicket(text="Test ticket")
    assert t.text == "Test ticket"
    assert t.channel == TicketChannel.API
    assert len(t.id) == 8


def test_triage_result_validation():
    tr = TriageResult(category=TicketCategory.BILLING, urgency=UrgencyLevel.HIGH,
                      sentiment_score=-0.8, confidence=0.95, reasoning="test")
    assert tr.category == TicketCategory.BILLING
    assert tr.urgency == UrgencyLevel.HIGH
    assert tr.sentiment_score == -0.8


def test_triage_sentiment_bounds():
    with pytest.raises(Exception):
        TriageResult(category=TicketCategory.OTHER, urgency=UrgencyLevel.LOW,
                     sentiment_score=2.0, confidence=0.5)


def test_eval_scores_composite():
    scores = EvalScores(faithfulness=0.9, answer_relevancy=0.8, context_recall=0.7,
                        context_precision=0.6, resolution_actionability=0.5)
    expected = 0.9*0.30 + 0.8*0.25 + 0.7*0.20 + 0.6*0.15 + 0.5*0.10
    assert abs(scores.composite - expected) < 0.001


def test_eval_scores_composite_zero():
    scores = EvalScores()
    assert scores.composite == 0.0


def test_pipeline_state_complete():
    t = SupportTicket(text="test")
    state = PipelineState(ticket=t)
    assert not state.is_complete
    assert not state.passed_eval
    state.evaluation = EvalResult(passed=True)
    assert state.is_complete
    assert state.passed_eval


def test_retrieved_document():
    doc = RetrievedDocument(doc_id="abc123", text="test doc", score=0.95,
                            metadata={"category": "billing"})
    assert doc.doc_id == "abc123"
    assert doc.score == 0.95


def test_draft_result_hallucination():
    draft = DraftResult(response_text="test", hallucination_flag=True, confidence=0.3)
    assert draft.hallucination_flag is True


def test_retrieval_result():
    rr = RetrievalResult(documents=[], scores=[], query_used="test", retrieval_method="hybrid")
    assert rr.retrieval_method == "hybrid"
    assert len(rr.documents) == 0
