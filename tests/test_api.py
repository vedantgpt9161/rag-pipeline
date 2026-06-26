"""
Integration tests for the RAG Pipeline API.
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_rag_chain():
    chain = MagicMock()
    chain.query.return_value = {
        "question": "What is RAG?",
        "answer": "RAG stands for Retrieval-Augmented Generation.",
        "sources": [{"content": "RAG retrieves context...", "source": "test.pdf", "page": 1}],
        "num_sources": 1,
    }
    return chain


@pytest.fixture
def mock_ingestion():
    pipeline = MagicMock()
    pipeline.vectorstore._collection.count.return_value = 42
    pipeline.collection_name = "rag_documents"
    pipeline.get_vectorstore.return_value = MagicMock()
    return pipeline


@pytest.fixture
def client(mock_rag_chain, mock_ingestion):
    from src.api.main import app, rag_chain, ingestion_pipeline
    import src.api.main as api_module

    api_module.rag_chain = mock_rag_chain
    api_module.ingestion_pipeline = mock_ingestion
    api_module.evaluator = MagicMock()

    with TestClient(app) as c:
        yield c


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_components(self, client):
        data = response = client.get("/health").json()
        assert "components" in data
        assert "documents_indexed" in data["components"]

    def test_health_status_is_healthy(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"


class TestQueryEndpoint:
    def test_valid_query_returns_200(self, client):
        response = client.post("/query", json={"question": "What is RAG?"})
        assert response.status_code == 200

    def test_query_response_has_required_fields(self, client):
        data = client.post("/query", json={"question": "What is RAG?"}).json()
        assert "answer" in data
        assert "sources" in data
        assert "latency_ms" in data

    def test_empty_question_returns_400(self, client):
        response = client.post("/query", json={"question": "   "})
        assert response.status_code == 400

    def test_session_id_preserved(self, client):
        data = client.post(
            "/query", json={"question": "What is RAG?", "session_id": "test-123"}
        ).json()
        assert data["session_id"] == "test-123"


class TestStatsEndpoint:
    def test_stats_returns_count(self, client):
        data = client.get("/stats").json()
        assert "total_chunks_indexed" in data
        assert data["total_chunks_indexed"] == 42


class TestChunkingLogic:
    """Unit tests for ingestion logic without vector store."""

    def test_chunk_overlap_creates_context(self):
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        text = "A" * 80 + " " + "B" * 80
        chunks = splitter.create_documents([text])
        assert len(chunks) >= 1

    def test_empty_text_returns_no_chunks(self):
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        chunks = splitter.create_documents([""])
        assert len(chunks) == 0
