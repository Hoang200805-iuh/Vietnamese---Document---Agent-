"""API: health + kiểm tra đầu vào (không gọi model)."""
from fastapi.testclient import TestClient

from app.api.main import app

client = TestClient(app)


def test_health_reports_services():
    r = client.get("/health")
    assert r.status_code == 200 and set(r.json()) >= {"status", "postgres", "qdrant"}


def test_upload_rejects_non_image():
    assert client.post("/upload", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415


def test_chat_rejects_empty_question():
    assert client.post("/chat", json={"question": "   "}).status_code == 422
