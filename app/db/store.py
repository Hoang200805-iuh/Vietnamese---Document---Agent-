"""Lưu hoá đơn đã trích xuất vào PostgreSQL (DB `docai` trong docker-compose).

    from app.db.store import ReceiptStore
    store = ReceiptStore()          # đọc POSTGRES_* từ .env; tạo bảng nếu chưa có
    store.save(state)               # state của Extractor agent -> id hoá đơn

Khoá tự nhiên là hash nội dung ảnh: chạy lại cùng ảnh thì CẬP NHẬT bản ghi (và thay toàn bộ dòng món),
không tạo bản trùng. Hoá đơn còn lỗi kiểm tra vẫn được lưu, với needs_review = true để người kiểm tra.

Tên cửa hàng: merchant_raw = như model đọc trên hoá đơn; merchant = tên CHUẨN HOÁ dùng để gom nhóm.
Cùng 1 cửa hàng có thể bị đọc thành "SIÊU THỊ MINI AN PHÚ", "Bún Bò Huế 0 Thoa" (số 0), "Bảy Hiển"...
-> GROUP BY merchant tách 1 cửa hàng thành nhiều nhóm. canonicalize_merchants() gom các tên giống nhau
(bỏ dấu + viết thường, độ giống >= MERGE_THRESHOLD) và lấy cách viết xuất hiện nhiều nhất làm tên chuẩn.
"""
from __future__ import annotations

import json
import os
import re

from dotenv import dotenv_values

from app.cache import ROOT, file_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id                SERIAL PRIMARY KEY,
    image_hash        TEXT NOT NULL UNIQUE,
    source_id         TEXT,
    merchant          TEXT,             -- tên chuẩn hoá (canonicalize_merchants)
    merchant_raw      TEXT,             -- tên như đọc trên hoá đơn
    receipt_date      DATE,
    subtotal          BIGINT,
    discount          BIGINT NOT NULL DEFAULT 0,
    total             BIGINT,
    payment_method    TEXT,
    category          TEXT,
    category_source   TEXT,
    needs_review      BOOLEAN NOT NULL DEFAULT FALSE,
    validation_errors JSONB NOT NULL DEFAULT '[]',
    attempts          INT NOT NULL DEFAULT 1,
    ocr_text          TEXT,
    raw               JSONB,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS receipt_items (
    id          SERIAL PRIMARY KEY,
    receipt_id  INT NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    line_no     INT NOT NULL,
    name        TEXT NOT NULL,
    qty         NUMERIC(12, 3) NOT NULL,
    unit_price  BIGINT,
    line_total  BIGINT NOT NULL
);
ALTER TABLE receipts ADD COLUMN IF NOT EXISTS merchant_raw TEXT;
UPDATE receipts SET merchant_raw = merchant WHERE merchant_raw IS NULL AND merchant IS NOT NULL;
CREATE INDEX IF NOT EXISTS receipts_date_idx ON receipts (receipt_date);
CREATE INDEX IF NOT EXISTS receipts_category_idx ON receipts (category);
CREATE INDEX IF NOT EXISTS receipt_items_receipt_idx ON receipt_items (receipt_id);
"""

UPSERT = """
INSERT INTO receipts (image_hash, source_id, merchant, merchant_raw, receipt_date, subtotal, discount, total, payment_method,
                      category, category_source, needs_review, validation_errors, attempts, ocr_text, raw)
VALUES (%(image_hash)s, %(source_id)s, %(merchant)s, %(merchant)s, %(date)s, %(subtotal)s, %(discount)s, %(total)s,
        %(payment_method)s, %(category)s, %(category_source)s, %(needs_review)s, %(errors)s, %(attempts)s,
        %(ocr_text)s, %(raw)s)
ON CONFLICT (image_hash) DO UPDATE SET
    source_id = EXCLUDED.source_id, merchant = EXCLUDED.merchant, merchant_raw = EXCLUDED.merchant_raw,
    receipt_date = EXCLUDED.receipt_date,
    subtotal = EXCLUDED.subtotal, discount = EXCLUDED.discount, total = EXCLUDED.total,
    payment_method = EXCLUDED.payment_method, category = EXCLUDED.category,
    category_source = EXCLUDED.category_source, needs_review = EXCLUDED.needs_review,
    validation_errors = EXCLUDED.validation_errors, attempts = EXCLUDED.attempts,
    ocr_text = EXCLUDED.ocr_text, raw = EXCLUDED.raw, updated_at = now()
RETURNING id
"""


def dsn() -> str:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    if env.get("DATABASE_URL"):
        return env["DATABASE_URL"]
    return (f"host={env.get('POSTGRES_HOST', 'localhost')} port={env.get('POSTGRES_PORT', '5432')} "
            f"dbname={env.get('POSTGRES_DB', 'docai')} user={env.get('POSTGRES_USER', 'docai')} "
            f"password={env.get('POSTGRES_PASSWORD', '')}")


def row_params(state: dict) -> dict:
    """State của agent -> tham số cho câu UPSERT (tách riêng để test không cần DB)."""
    r = state["receipt"]
    return {
        "image_hash": state.get("image_hash") or file_hash(state["image_path"]),   # CI: không có file ảnh
        "source_id": state.get("source_id"),
        "merchant": r.get("merchant"), "date": r.get("date"), "subtotal": r.get("subtotal"),
        "discount": r.get("discount") or 0, "total": r.get("total"),
        "payment_method": r.get("payment_method"), "category": r.get("category"),
        "category_source": state.get("category_source"),
        "needs_review": bool(state.get("needs_review")),
        "errors": json.dumps(state.get("errors") or [], ensure_ascii=False),
        "attempts": len(state.get("attempts") or []) or 1,
        "ocr_text": state.get("ocr_text"),
        "raw": json.dumps(r, ensure_ascii=False),
    }


MERGE_THRESHOLD = 90


def _fold(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w]", " ", s).split())


def _nice(name: str) -> str:
    """Tên in hoa toàn bộ -> viết hoa chữ cái đầu ("SIÊU THỊ MINI AN PHÚ" -> "Siêu Thị Mini An Phú")."""
    return name.title() if name.isupper() else name


def merchant_clusters(counts: dict[str, int], threshold: int = MERGE_THRESHOLD) -> dict[str, str]:
    """{tên gốc: số hoá đơn} -> {tên gốc: tên chuẩn}. Gom tham lam theo tần suất giảm dần."""
    from rapidfuzz import fuzz
    reps: list[tuple[str, str]] = []          # (dạng bỏ dấu của đại diện, tên chuẩn)
    out: dict[str, str] = {}
    # tên xuất hiện nhiều trước; hoà thì ưu tiên tên không in hoa toàn bộ (đẹp hơn để hiển thị)
    for name in sorted(counts, key=lambda n: (-counts[n], n.isupper(), n)):
        f = _fold(name)
        match = next((canon for rf, canon in reps if fuzz.ratio(f, rf) >= threshold), None)
        if match is None:
            match = _nice(name)
            reps.append((f, match))
        out[name] = match
    return out


def check_schema_name(schema: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,40}", schema):
        raise ValueError(f"Tên schema không hợp lệ: {schema!r}")
    return schema


class ReceiptStore:
    """schema: 'public' (dữ liệu người dùng) | 'qa_agent', 'qa_gold' (kho hỏi đáp dùng cho eval)."""

    def __init__(self, conninfo: str | None = None, schema: str = "public", auto_canonicalize: bool = True):
        import psycopg
        self.schema = check_schema_name(schema)
        self.auto_canonicalize = auto_canonicalize    # nạp hàng loạt thì tắt, gọi canonicalize_merchants() 1 lần
        self.conn = psycopg.connect(conninfo or dsn(), autocommit=True)   # mỗi save() là 1 transaction riêng
        with self.conn.transaction():
            self.conn.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
            self.conn.execute(f"SET search_path TO {self.schema}")
            self.conn.execute(SCHEMA)

    def clear(self) -> None:
        with self.conn.transaction():
            self.conn.execute("TRUNCATE receipt_items, receipts RESTART IDENTITY")

    def save(self, state: dict) -> int | None:
        if "_parse_error" in state["receipt"]:
            return None
        p = row_params(state)
        with self.conn.transaction():
            rid = self.conn.execute(UPSERT, p).fetchone()[0]
            self.conn.execute("DELETE FROM receipt_items WHERE receipt_id = %s", (rid,))
            items = state["receipt"].get("items") or []
            if items:
                with self.conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO receipt_items (receipt_id, line_no, name, qty, unit_price, line_total)"
                        " VALUES (%s, %s, %s, %s, %s, %s)",
                        [(rid, i, it["name"], it.get("qty", 1), it.get("unit_price"), it["line_total"])
                         for i, it in enumerate(items, 1)])
        if self.auto_canonicalize:
            self.canonicalize_merchants()
        return rid

    def canonicalize_merchants(self) -> int:
        """Cập nhật cột merchant = tên chuẩn của merchant_raw. Trả về số tên chuẩn."""
        rows = self.conn.execute(
            "SELECT merchant_raw, count(*) FROM receipts WHERE merchant_raw IS NOT NULL GROUP BY 1").fetchall()
        mapping = merchant_clusters(dict(rows))
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.executemany("UPDATE receipts SET merchant = %s WHERE merchant_raw = %s AND merchant IS DISTINCT FROM %s",
                                [(canon, raw, canon) for raw, canon in mapping.items()])
        return len(set(mapping.values()))

    def close(self) -> None:
        self.conn.close()
