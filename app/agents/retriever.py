"""Retriever: tìm hoá đơn theo câu hỏi trên Qdrant — 3 chế độ BM25 / dense (bge-m3) / hybrid (RRF).

    from app.agents.retriever import ReceiptIndex
    idx = ReceiptIndex("qa_agent")             # collection receipts_qa_agent
    idx.build(rows)                            # rows = load_receipts(conn, "qa_agent")
    idx.search("tôi mua đồ uống có cồn ở đâu", k=5, mode="hybrid")

Mỗi hoá đơn = 1 điểm Qdrant với 2 vector:
- "dense": bge-m3 (1024 chiều, cosine) của đoạn văn mô tả hoá đơn.
- "bm25" : vector thưa, trọng số TF kiểu BM25 (k1 = 1.2, b = 0.75) tính phía client; IDF do Qdrant
           tính (Modifier.IDF) -> điểm = BM25 chuẩn. Token: âm tiết viết thường + bản bỏ dấu
           (chịu được người dùng gõ không dấu / OCR sai dấu).
Hybrid: lấy top-20 của mỗi bên rồi trộn bằng Reciprocal Rank Fusion (k = 60, tính phía client).
"""
from __future__ import annotations

import os
import re
import unicodedata
import zlib
from collections import Counter
from datetime import date

from dotenv import dotenv_values

from app.cache import ROOT

MODES = ("bm25", "dense", "hybrid")
EMBED_MODEL = "BAAI/bge-m3"
K1, B = 1.2, 0.75
PREFETCH = 20
RRF_K = 60

CATEGORY_VI = {"food_and_drink": "ăn uống (quán ăn, cà phê)", "groceries": "đi chợ, siêu thị, tạp hoá",
               "shopping": "mua sắm", "other": "khác"}
PAYMENT_VI = {"cash": "tiền mặt", "card": "thẻ", "bank_transfer": "chuyển khoản", "e_wallet": "ví điện tử"}


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
def load_receipts(conn, schema: str) -> list[dict]:
    """Đọc hoá đơn + dòng món từ Postgres (schema đã kiểm tra tên)."""
    from app.db.store import check_schema_name
    s = check_schema_name(schema)
    rows = conn.execute(
        f"SELECT r.id, r.source_id, r.merchant, r.receipt_date, r.total, r.category, r.payment_method,"
        f" r.discount, coalesce(array_agg(i.name ORDER BY i.line_no) FILTER (WHERE i.id IS NOT NULL), '{{}}')"
        f" FROM {s}.receipts r LEFT JOIN {s}.receipt_items i ON i.receipt_id = r.id GROUP BY r.id ORDER BY r.id"
    ).fetchall()
    keys = ("id", "source_id", "merchant", "date", "total", "category", "payment_method", "discount", "items")
    return [dict(zip(keys, r)) for r in rows]


def vnd(n: int | None) -> str:
    return "không rõ" if n is None else f"{n:,}".replace(",", ".") + " đồng"


def doc_text(r: dict) -> str:
    d: date | None = r.get("date")
    when = f"Ngày {d.day}/{d.month}/{d.year} ({d.isoformat()}), tháng {d.month}/{d.year}." if d else "Không rõ ngày."
    parts = [f"Hoá đơn {r.get('merchant') or 'không rõ cửa hàng'}.", when]
    if r.get("category"):
        parts.append(f"Danh mục: {CATEGORY_VI.get(r['category'], r['category'])}.")
    if r.get("payment_method"):
        parts.append(f"Thanh toán: {PAYMENT_VI.get(r['payment_method'], r['payment_method'])}.")
    if r.get("items"):
        parts.append("Các món: " + "; ".join(r["items"]) + ".")
    parts.append(f"Tổng tiền: {vnd(r.get('total'))}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# BM25 (vector thưa)
# ---------------------------------------------------------------------------
def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"\w+", unicodedata.normalize("NFC", text.lower()))
    out = []
    for t in toks:
        # thêm bản bỏ dấu cho MỌI token (tiền tố riêng để không trộn IDF với từ có dấu):
        # "ruou" gõ không dấu khớp "~ruou" của "rượu" trong hoá đơn
        out += [t, "~" + fold(t)]
    return out


def _tid(tok: str) -> int:
    return zlib.crc32(tok.encode()) & 0x7FFFFFFF


def bm25_doc_vectors(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    toks = [tokenize(t) for t in texts]
    avgdl = sum(len(t) for t in toks) / max(len(toks), 1)
    out = []
    for t in toks:
        tf = Counter(t)
        norm = K1 * (1 - B + B * len(t) / avgdl)
        idx = [_tid(w) for w in tf]
        val = [c * (K1 + 1) / (c + norm) for c in tf.values()]
        out.append((idx, val))
    return out


def bm25_query_vector(text: str) -> tuple[list[int], list[float]]:
    tf = Counter(tokenize(text))
    return [_tid(w) for w in tf], [1.0] * len(tf)


# ---------------------------------------------------------------------------
# Dense (bge-m3)
# ---------------------------------------------------------------------------
_EMBEDDER = None


def embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        import torch
        from sentence_transformers import SentenceTransformer
        cuda = torch.cuda.is_available()
        # fp16 trên GPU: bản fp32 (2.2 GB) không nạp được trên GPU 6 GB của máy dev
        _EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cuda" if cuda else "cpu",
                                        model_kwargs={"dtype": torch.float16} if cuda else {})
    return _EMBEDDER


def embed(texts: list[str]) -> list[list[float]]:
    return embedder().encode(texts, normalize_embeddings=True, batch_size=16).tolist()


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------
_EMBEDDED = None


def qdrant_client():
    """Server Qdrant (QDRANT_URL) hoặc Qdrant nhúng trong tiến trình (QDRANT_PATH, vd. Hugging Face Spaces: không
    chạy được container phụ). Bản nhúng khoá thư mục dữ liệu -> chỉ 1 client dùng chung cho cả tiến trình."""
    global _EMBEDDED
    from qdrant_client import QdrantClient
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    if env.get("QDRANT_PATH"):
        if _EMBEDDED is None:
            _EMBEDDED = QdrantClient(path=env["QDRANT_PATH"])
        return _EMBEDDED
    return QdrantClient(url=env.get("QDRANT_URL") or f"http://localhost:{env.get('QDRANT_PORT', '6333')}")


class ReceiptIndex:
    def __init__(self, schema: str = "public", client=None):
        self.collection = f"receipts_{schema}"
        self.client = client or qdrant_client()

    def build(self, rows: list[dict]) -> int:
        from qdrant_client import models as m
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": m.VectorParams(size=1024, distance=m.Distance.COSINE)},
            sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)},
        )
        texts = [doc_text(r) for r in rows]
        dense, sparse = embed(texts), bm25_doc_vectors(texts)
        points = [
            m.PointStruct(id=r["id"], vector={"dense": dv, "bm25": m.SparseVector(indices=si, values=sv)},
                          payload={"receipt_id": r["id"], "source_id": r.get("source_id"),
                                   "merchant": r.get("merchant"),
                                   "date": r["date"].isoformat() if r.get("date") else None,
                                   "total": r.get("total"), "text": t})
            for r, t, dv, (si, sv) in zip(rows, texts, dense, sparse)
        ]
        self.client.upsert(self.collection, points=points, wait=True)
        return len(points)

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        from qdrant_client import models as m
        if mode not in MODES:
            raise ValueError(f"mode phải là một trong {MODES}")
        si, sv = bm25_query_vector(query)
        sparse = m.SparseVector(indices=si, values=sv)

        def q(vec, using, limit):
            pts = self.client.query_points(self.collection, query=vec, using=using, limit=limit).points
            # điểm bằng nhau -> xếp theo id cho kết quả lặp lại được
            return sorted(pts, key=lambda p: (-p.score, p.id))

        if mode == "bm25":
            pts = q(sparse, "bm25", k)
        elif mode == "dense":
            pts = q(embed([query])[0], "dense", k)
        else:
            # RRF tự tính (k = 60, chuẩn của Cormack et al.) thay cho Fusion.RRF của Qdrant: bản server
            # xếp các điểm hoà ngẫu nhiên -> top-5 khác nhau giữa 2 lần chạy cùng câu hỏi.
            score, by_id = {}, {}
            for pts in (q(embed([query])[0], "dense", PREFETCH), q(sparse, "bm25", PREFETCH)):
                for rank, p in enumerate(pts, 1):
                    score[p.id] = score.get(p.id, 0.0) + 1.0 / (RRF_K + rank)
                    by_id[p.id] = p
            top = sorted(score, key=lambda i: (-score[i], i))[:k]
            return [{**by_id[i].payload, "score": round(score[i], 6)} for i in top]
        return [{**p.payload, "score": p.score} for p in pts]
