"""Lưu hoá đơn vào Postgres thật (bỏ qua nếu chưa `docker compose up -d postgres`)."""
import uuid

import pytest

from app.db.store import ReceiptStore


@pytest.fixture
def store():
    try:
        s = ReceiptStore()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Không kết nối được Postgres: {e}")
    yield s
    s.close()


def state(img, total, items):
    return {"image_path": str(img), "source_id": "test_tmp", "attempts": [{}], "errors": [],
            "needs_review": False, "category_source": "model", "ocr_text": "x",
            "receipt": {"merchant": "Cà phê Mộc", "date": "2026-11-12", "items": items, "subtotal": None,
                        "discount": 0, "total": total, "payment_method": None, "category": "food_and_drink"}}


def test_upsert_replaces_items(store, tmp_path):
    img = tmp_path / "r.jpg"
    img.write_bytes(uuid.uuid4().bytes)
    it = {"name": "Bạc xỉu", "qty": 2, "unit_price": None, "line_total": 50000}
    rid = store.save(state(img, 50000, [it, it]))
    try:
        rid2 = store.save(state(img, 60000, [it]))     # chạy lại cùng ảnh -> cập nhật, không tạo bản trùng
        assert rid2 == rid
        row = store.conn.execute("SELECT total, merchant FROM receipts WHERE id = %s", (rid,)).fetchone()
        n = store.conn.execute("SELECT count(*) FROM receipt_items WHERE receipt_id = %s", (rid,)).fetchone()[0]
        assert row == (60000, "Cà phê Mộc") and n == 1
    finally:
        with store.conn.transaction():
            store.conn.execute("DELETE FROM receipts WHERE id = %s", (rid,))
