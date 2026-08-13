"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_api.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests core FastAPI endpoints using TestClient while mocking heavyweight
    retrieval and LLM dependencies.
===============================================================================
"""
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "name" in response.json()


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_endpoint_with_mocked_pipeline():
    with patch(
        "app.main.pipeline"
    ) as pipeline_factory:
        pipeline_factory.return_value.answer.return_value = (
            "Answer [Source 1]",
            [
                {
                    "rank": 1,
                    "document": "sample.txt",
                    "page": None,
                    "chunk_id": "d1:1",
                    "score": 0.9,
                    "excerpt": "sample text",
                }
            ],
        )

        response = client.post(
            "/api/chat/query",
            json={
                "question": "What is the answer?",
                "conversation_id": "test",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Answer [Source 1]"
    assert body["retrieval_count"] == 1


def test_query_validation_rejects_empty_question():
    response = client.post(
        "/api/chat/query",
        json={
            "question": "",
            "conversation_id": "test",
        },
    )

    assert response.status_code == 422
