"""Tests for Triage Agent."""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from models.schemas import SupportTicket, PipelineState, TicketCategory, UrgencyLevel


@pytest.mark.asyncio
async def test_triage_agent_billing():
    """Test triage correctly classifies a billing ticket."""
    mock_result = {
        "parsed": {
            "category": "billing", "urgency": "high",
            "sentiment_score": -0.7, "confidence": 0.92,
            "reasoning": "Duplicate charge complaint"
        },
        "content": "{}", "latency_ms": 100, "tokens": 50,
    }
    with patch("agents.triage_agent.get_llm_gateway") as mock_gw:
        gw = MagicMock()
        gw.complete_json = AsyncMock(return_value=mock_result)
        mock_gw.return_value = gw

        from agents.triage_agent import triage_agent
        state = PipelineState(ticket=SupportTicket(text="I was charged twice for order #123"))
        result = await triage_agent(state)

        assert result.triage is not None
        assert result.triage.category == TicketCategory.BILLING
        assert result.triage.urgency == UrgencyLevel.HIGH
        assert result.triage.confidence == 0.92


@pytest.mark.asyncio
async def test_triage_agent_low_confidence():
    """Test triage handles low confidence gracefully."""
    mock_result = {
        "parsed": {"category": "other", "urgency": "medium",
                    "sentiment_score": 0.0, "confidence": 0.3, "reasoning": "Ambiguous"},
        "content": "{}", "latency_ms": 100, "tokens": 50,
    }
    with patch("agents.triage_agent.get_llm_gateway") as mock_gw:
        gw = MagicMock()
        gw.complete_json = AsyncMock(return_value=mock_result)
        mock_gw.return_value = gw

        from agents.triage_agent import triage_agent
        state = PipelineState(ticket=SupportTicket(text="hmm not sure"))
        result = await triage_agent(state)
        assert result.triage.confidence == 0.3


@pytest.mark.asyncio
async def test_triage_agent_error_fallback():
    """Test triage provides fallback on LLM error."""
    with patch("agents.triage_agent.get_llm_gateway") as mock_gw:
        gw = MagicMock()
        gw.complete_json = AsyncMock(side_effect=Exception("API Error"))
        mock_gw.return_value = gw

        from agents.triage_agent import triage_agent
        state = PipelineState(ticket=SupportTicket(text="test"))
        result = await triage_agent(state)
        assert result.triage is not None
        assert result.triage.category == TicketCategory.OTHER
        assert result.triage.confidence == 0.0
        assert "Triage failed" in (result.error or "")
