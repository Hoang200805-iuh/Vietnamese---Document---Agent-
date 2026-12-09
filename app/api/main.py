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
import os
import re
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
UPLOADS = ROOT / "data" / "uploads"          # data/**/*.jpg nằm trong .gitignore
SCHEMA = "public"
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg": ".jpg", "image/png": ".png"}

app = FastAPI(title="vn-docai-agent", version="0.4")


@app.on_event("startup")
def _preload_models() -> None:
    """PRELOAD_MODELS=ollama,vintern-1b -> nạp sẵn ở luồng nền (API vẫn nhận request ngay)."""
    keys = [k.strip() for k in os.environ.get("PRELOAD_MODELS", "").split(",") if k.strip()]
    if not keys:
        return

    def run():
        from app.agents.extractor import preload
        for k in keys:
            try:
                print(f"[preload] {k}: {preload(k)} s", flush=True)
            except Exception as e:  # noqa: BLE001 — nạp sẵn thất bại không được làm sập API
                print(f"[preload] {k} lỗi: {e}", flush=True)
    threading.Thread(target=run, daemon=True, name="preload").start()
_lock = threading.Lock()      # OCR/GPU + dựng lại chỉ mục: xử lý tuần tự

# Giới hạn request / IP trong cửa sổ trượt (demo công khai: không để 1 người dùng hết quota model của ngày).
# Đặt RATE_UPLOAD_PER_HOUR / RATE_CHAT_PER_HOUR = 0 để tắt.
LIMITS = {"upload": int(os.environ.get("RATE_UPLOAD_PER_HOUR", "20")),
          "chat": int(os.environ.get("RATE_CHAT_PER_HOUR", "60"))}
_hits: dict[tuple[str, str], deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limit(kind: str, request: Request, window: float = 3600.0) -> None:
    limit = LIMITS[kind]
    if limit <= 0:
        return
    # sau Nginx: IP thật ở X-Forwarded-For (Nginx ghi đè header này, client không giả được)
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.monotonic()
    with _hits_lock:
        q = _hits[(kind, ip)]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, f"Quá {limit} lượt {kind}/giờ, vui lòng thử lại sau.",
                                headers={"Retry-After": str(int(window - (now - q[0])) + 1)})
        q.append(now)


# Demo công khai (MULTI_SESSION=1, vd. Hugging Face Spaces): mỗi phiên trình duyệt có kho riêng (schema Postgres +
# collection Qdrant "s_<id>"), ảnh tải lên chỉ vào kho của phiên đó; kho "demo" (hoá đơn tổng hợp) chỉ đọc, dùng chung.
# Chạy local (mặc định): 2 kho tách nhau
#   - MY_SCHEMA (my_receipts): hoá đơn người dùng tải lên -> "Hoá đơn của tôi", lưu lâu dài
#   - SCHEMA (public): kho mẫu (hoá đơn dev tổng hợp + MC-OCR), chỉ để demo/hỏi thử
# MY_SCHEMA=public -> quay lại 1 kho chung như trước.
MULTI_SESSION = os.environ.get("MULTI_SESSION", "0") == "1"
DEMO_SCHEMA = "demo"
MY_SCHEMA = os.environ.get("MY_SCHEMA", "my_receipts")
_SESSION_RE = re.compile(r"^[0-9a-f]{32}$")
_known_schemas: set[str] = set()


def schema_for(request: Request, store: str = "mine") -> str:
    if not MULTI_SESSION:
        return SCHEMA if store == "demo" else MY_SCHEMA
    if store == "demo":
        return DEMO_SCHEMA
    sid = request.headers.get("x-session-id", "")
    if not _SESSION_RE.match(sid):
        raise HTTPException(400, "Thiếu hoặc sai X-Session-Id (32 ký tự hex)")
    return "s_" + sid[:20]


def ensure_session_schema(schema: str) -> None:
    """Lần đầu dùng kho (phiên / kho của tôi): tạo schema + cấp quyền SELECT cho user chỉ đọc của tool SQL."""
    if schema in _known_schemas or schema == SCHEMA:
        return
    from app.db.sql_tool import ensure_readonly_role
    from app.db.store import ReceiptStore
    st = ReceiptStore(schema=schema)
    try:
        ensure_readonly_role(st.conn, [schema])
    finally:
        st.close()
    _known_schemas.add(schema)


def schema_count(schema: str) -> int:
    """Số hoá đơn trong kho (0 nếu kho chưa có bảng)."""
    import psycopg

    from app.db.store import check_schema_name, dsn
    schema = check_schema_name(schema)
    with psycopg.connect(dsn(), autocommit=True) as c:
        if not c.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = %s AND table_name = 'receipts'",
                         (schema,)).fetchone():
            return 0
        return c.execute(f'SELECT count(*) FROM "{schema}".receipts').fetchone()[0]


def schema_has_data(schema: str) -> bool:
    import psycopg

    from app.db.store import check_schema_name, dsn
    schema = check_schema_name(schema)
    with psycopg.connect(dsn(), autocommit=True) as c:
        if not c.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = %s AND table_name = 'receipts'",
                         (schema,)).fetchone():
            return False
        return bool(c.execute(f'SELECT 1 FROM "{schema}".receipts LIMIT 1').fetchone())


@lru_cache(maxsize=32)
def extractor_graph(schema: str = SCHEMA, model: str | None = None):
    """model: key trong extractor_choices() (None = mặc định theo LLM_PROVIDER)."""
    from app.agents.extractor import VLM_KEYS, make_extractor_by_key
    from app.agents.graph import DEFAULT_MAX_RETRIES, build_extractor
    from app.db.store import ReceiptStore
    retries = int(os.environ.get("EXTRACT_MAX_RETRIES", DEFAULT_MAX_RETRIES))  # Qwen: 0 tốt hơn (hướng 1)
    if model in VLM_KEYS:
        retries = 0                               # VLM giải mã tham lam: thử lại cho cùng kết quả
    ex = make_extractor_by_key(model) if model else None
    return build_extractor(extractor=ex, store=ReceiptStore(schema=schema), max_retries=retries)


@lru_cache(maxsize=32)
def analyst_graph(schema: str = SCHEMA):
    from app.agents.analyst import build_analyst
    return build_analyst(schema=schema)


def rebuild_index(schema: str = SCHEMA) -> int:
    from app.agents.retriever import ReceiptIndex, load_receipts
    from app.db.store import ReceiptStore
    store = ReceiptStore(schema=schema)
    try:
        return ReceiptIndex(schema).build(load_receipts(store.conn, schema))
    finally:
        store.close()


def _quota_guard(e: Exception) -> None:
    """Lỗi quota/quá tải của LLM -> 503 có thông báo rõ (thay vì 500 chung chung)."""
    if "Không gọi được Ollama" in str(e):
        raise HTTPException(503, "Model local (Ollama) chưa chạy, vui lòng thử lại sau.") from e
    code = getattr(e, "code", None)
    if code == 429 or "RESOURCE_EXHAUSTED" in str(e):
        raise HTTPException(503, "Hết quota gọi model hôm nay, vui lòng thử lại sau.") from e
    if code in (500, 502, 503, 504):
        raise HTTPException(503, "Model đang quá tải, vui lòng thử lại sau ít phút.") from e


class ChatIn(BaseModel):
    question: str
    store: str = "mine"          # "mine": hoá đơn của tôi (hoặc của phiên) | "demo": kho hoá đơn mẫu


@app.get("/health")
def health() -> dict:
    status = {"postgres": False, "qdrant": False}
    try:
        from app.db.store import ReceiptStore
        ReceiptStore(schema=DEMO_SCHEMA if MULTI_SESSION else SCHEMA).close()
        status["postgres"] = True
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.agents.retriever import qdrant_client
        qdrant_client().get_collections()
        status["qdrant"] = True
    except Exception:  # noqa: BLE001
        pass
    from app.agents.extractor import extractor_choices, model_labels
    stores = {}
    if not MULTI_SESSION and status["postgres"]:
        try:
            stores = {"mine": schema_count(MY_SCHEMA), "demo": schema_count(SCHEMA)}
        except Exception:  # noqa: BLE001
            pass
    return {"status": "ok" if all(status.values()) else "degraded", **status, "multi_session": MULTI_SESSION,
            "stores": stores,
            **model_labels(), "extractors": extractor_choices()}


@app.post("/upload")
async def upload(request: Request, file: UploadFile = File(...), model: str | None = Form(None)) -> dict:
    from app.agents.extractor import VLM_KEYS, extractor_choices
    if model is not None and model not in extractor_choices():
        raise HTTPException(422, f"Model không hỗ trợ: {model}")
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Chỉ nhận ảnh JPEG hoặc PNG")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB)")
    schema = schema_for(request)
    rate_limit("upload", request)                 # chỉ tính lượt hợp lệ
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / (hashlib.sha256(data).hexdigest()[:24] + ALLOWED[file.content_type])
    path.write_bytes(data)
    from app.tracing import flush, node_span, trace_request
    with _lock, trace_request("upload", input={"filename": file.filename, "bytes": len(data)}) as tr:
        ensure_session_schema(schema)
        try:
            inp = {"image_path": str(path), "source_id": f"upload:{file.filename}"}
            if model in VLM_KEYS:
                inp["ocr_text"] = ""                  # VLM đọc thẳng ảnh -> bỏ bước OCR
            st = extractor_graph(schema, model).invoke(inp)
        except Exception as e:  # noqa: BLE001
            _quota_guard(e)
            raise
        with node_span("rebuild_index"):
            rebuild_index(schema)
        if tr is not None:
            tr.update(output={"receipt": st["receipt"], "needs_review": st["needs_review"]})
    flush()
    return {"receipt_id": st.get("db_id"), "receipt": st["receipt"], "needs_review": st["needs_review"],
            "errors": st["errors"], "attempts": len(st["attempts"]), "category_source": st.get("category_source"),
            "model": model or "default",
            "latency": round(sum(a.get("latency", 0) or 0 for a in st["attempts"]), 1)}


@app.post("/chat")
def chat(body: ChatIn, request: Request) -> dict:
    q = body.question.strip()
    if not q:
        raise HTTPException(422, "Câu hỏi trống")
    if len(q) > 500:
        raise HTTPException(422, "Câu hỏi quá dài (tối đa 500 ký tự)")
    if body.store not in ("mine", "demo"):
        raise HTTPException(422, "store phải là 'mine' hoặc 'demo'")
    schema = schema_for(request, body.store)
    if body.store == "mine" and schema != SCHEMA and not schema_has_data(schema):
        return {"answer": "Bạn chưa tải hoá đơn nào lên. Hãy tải ảnh ở tab Trích xuất, hoặc hỏi trên kho hoá đơn mẫu.",
                "citations": [], "route": None, "sql": None, "search_query": None}
    rate_limit("chat", request)
    from app.tracing import flush, trace_request
    with trace_request("chat", input={"question": q}) as tr:
        try:
            st = analyst_graph(schema).invoke({"question": q})
        except Exception as e:  # noqa: BLE001
            _quota_guard(e)
            raise
        if tr is not None:
            tr.update(output={"answer": st.get("answer"), "route": st.get("route"), "citations": st.get("citations")})
    flush()
    return {"answer": st.get("answer"), "citations": st.get("citations", []), "route": st.get("route"),
            "sql": st.get("sql"), "search_query": st.get("search_query")}
