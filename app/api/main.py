"""API FastAPI: upload ảnh hoá đơn -> Extractor agent -> Postgres + Qdrant; hỏi đáp -> Analyst agent.

    docker compose up -d postgres qdrant
    uvicorn app.api.main:app --port 8000
    curl -F file=@hoadon.jpg localhost:8000/upload
    curl -H "Content-Type: application/json" -d '{"question": "Tháng 11 tôi chi bao nhiêu?"}' localhost:8000/chat

Dữ liệu người dùng nằm ở schema `public` (kho eval qa_agent / qa_gold tách riêng).
Sau mỗi lần upload, chỉ mục Qdrant của public được dựng lại từ Postgres (đủ nhanh với vài trăm hoá đơn
và giữ đúng thống kê BM25); khi dữ liệu lớn cần chuyển sang upsert từng hoá đơn.
"""
from __future__ import annotations

import hashlib
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
UPLOADS = ROOT / "data" / "uploads"          # data/**/*.jpg nằm trong .gitignore
SCHEMA = "public"
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg": ".jpg", "image/png": ".png"}

app = FastAPI(title="vn-docai-agent", version="0.4")
_lock = threading.Lock()      # OCR/GPU + dựng lại chỉ mục: xử lý tuần tự


@lru_cache
def extractor_graph():
    from app.agents.graph import build_extractor
    from app.db.store import ReceiptStore
    return build_extractor(store=ReceiptStore(schema=SCHEMA))


@lru_cache
def analyst_graph():
    from app.agents.analyst import build_analyst
    return build_analyst(schema=SCHEMA)


def rebuild_index() -> int:
    from app.agents.retriever import ReceiptIndex, load_receipts
    from app.db.store import ReceiptStore
    store = ReceiptStore(schema=SCHEMA)
    try:
        return ReceiptIndex(SCHEMA).build(load_receipts(store.conn, SCHEMA))
    finally:
        store.close()


class ChatIn(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    status = {"postgres": False, "qdrant": False}
    try:
        from app.db.store import ReceiptStore
        ReceiptStore(schema=SCHEMA).close()
        status["postgres"] = True
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.agents.retriever import qdrant_client
        qdrant_client().get_collections()
        status["qdrant"] = True
    except Exception:  # noqa: BLE001
        pass
    return {"status": "ok" if all(status.values()) else "degraded", **status}


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Chỉ nhận ảnh JPEG hoặc PNG")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB)")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / (hashlib.sha256(data).hexdigest()[:24] + ALLOWED[file.content_type])
    path.write_bytes(data)
    with _lock:
        st = extractor_graph().invoke({"image_path": str(path), "source_id": f"upload:{file.filename}"})
        rebuild_index()
    return {"receipt_id": st.get("db_id"), "receipt": st["receipt"], "needs_review": st["needs_review"],
            "errors": st["errors"], "attempts": len(st["attempts"]), "category_source": st.get("category_source")}


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    q = body.question.strip()
    if not q:
        raise HTTPException(422, "Câu hỏi trống")
    st = analyst_graph().invoke({"question": q})
    return {"answer": st.get("answer"), "citations": st.get("citations", []), "route": st.get("route"),
            "sql": st.get("sql"), "search_query": st.get("search_query")}
