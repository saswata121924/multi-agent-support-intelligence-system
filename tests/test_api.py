"""Tests for FastAPI endpoints."""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    # Patch ingest to avoid ChromaDB in tests
    with patch("api.main.ingest_documents"):
        from api.main import app
        return TestClient(app)


def test_health_endpoint(client):
    with patch("api.main.get_vector_store") as mock_vs:
        vs = MagicMock()
        vs.count.return_value = 20
        mock_vs.return_value = vs
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"


def test_evals_summary_empty(client):
    resp = client.get("/evals/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_processed"] == 0
