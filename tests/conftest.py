"""Shared test fixtures."""
import os
import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")
os.environ.setdefault("PRIMARY_MODEL", "gemini/gemini-2.5-flash")

@pytest.fixture
def sample_ticket():
    from models.schemas import SupportTicket
    return SupportTicket(text="I was charged twice for my subscription last month.")

@pytest.fixture
def sample_pipeline_state(sample_ticket):
    from models.schemas import PipelineState
    return PipelineState(ticket=sample_ticket)
