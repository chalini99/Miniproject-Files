import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "", "mode": "hybrid", "top_k": 5},
        {"query": "test", "mode": "hybrid", "top_k": 0},
        {"query": "test", "mode": "hybrid", "top_k": 21},
        {"query": "test", "mode": "hybrid", "top_k": True},
    ],
)
def test_invalid_search_requests(client, payload):
    response = client.post("/api/search", json=payload)
    assert response.status_code == 422


def test_invalid_retrieval_mode(client):
    response = client.post(
        "/api/search",
        json={"query": "test", "mode": "not-a-mode", "top_k": 5},
    )
    assert response.status_code == 400


def test_document_list_and_detail_endpoints(client):
    list_response = client.get("/api/documents?limit=3&search=network")
    assert list_response.status_code == 200
    data = list_response.json()
    assert "documents" in data
    assert "total" in data

    missing_response = client.get("/api/documents/doc_missing")
    assert missing_response.status_code == 404
