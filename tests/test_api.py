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


def test_quota_error_becomes_503(monkeypatch):
    import app.api.main as m

    class Boom:
        def invoke(self, _):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota")
    monkeypatch.setattr(m, "analyst_graph", lambda *_: Boom())
    r = client.post("/chat", json={"question": "Tháng 11 chi bao nhiêu?"})
    assert r.status_code == 503 and "quota" in r.json()["detail"]


def test_rate_limit_per_ip(monkeypatch):
    import app.api.main as m

    class Ok:
        def invoke(self, _):
            return {"answer": "ok", "citations": [], "route": "sql"}
    monkeypatch.setattr(m, "analyst_graph", lambda *_: Ok())
    monkeypatch.setitem(m.LIMITS, "chat", 2)
    m._hits.clear()
    codes = [client.post("/chat", json={"question": "a"}, headers={"x-forwarded-for": "1.2.3.4"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.post("/chat", json={"question": "a"}, headers={"x-forwarded-for": "5.6.7.8"}).status_code == 200


def test_multi_session_isolates_stores(monkeypatch):
    import app.api.main as m
    from fastapi import HTTPException
    from starlette.requests import Request

    def req(headers):
        return Request({"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers.items()]})
    monkeypatch.setattr(m, "MULTI_SESSION", True)
    a, b = "a" * 32, "b" * 32
    assert m.schema_for(req({"x-session-id": a})) != m.schema_for(req({"x-session-id": b}))
    assert m.schema_for(req({"x-session-id": a}), "demo") == "demo"
    for bad in ({}, {"x-session-id": "x; DROP SCHEMA demo"}, {"x-session-id": "A" * 32}):
        try:
            m.schema_for(req(bad))
            raise AssertionError("phải từ chối")
        except HTTPException as e:
            assert e.status_code == 400


def test_local_mode_separates_my_store_from_demo(monkeypatch):
    """Chạy local: ảnh tải lên + 'Hoá đơn của tôi' -> MY_SCHEMA; 'demo' -> kho mẫu public."""
    from types import SimpleNamespace

    import app.api.main as m
    monkeypatch.setattr(m, "MULTI_SESSION", False)
    monkeypatch.setattr(m, "MY_SCHEMA", "my_receipts")
    req = SimpleNamespace(headers={})
    assert m.schema_for(req) == "my_receipts"
    assert m.schema_for(req, "mine") == "my_receipts"
    assert m.schema_for(req, "demo") == m.SCHEMA == "public"
