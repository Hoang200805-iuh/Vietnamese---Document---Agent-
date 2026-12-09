"""Chuyển hoá đơn đã tải lên qua giao diện (source_id 'upload:...') từ kho mẫu public sang kho "Hoá đơn của tôi".

    python scripts/move_uploads.py              # public -> my_receipts (MY_SCHEMA)
    python scripts/move_uploads.py --dry-run    # chỉ liệt kê

Chạy một lần sau khi tách kho (trước đây mọi ảnh tải lên nằm chung public với dữ liệu dev). Giữ nguyên toàn bộ
dữ liệu (raw JSON, OCR, lỗi kiểm tra...), cấp lại quyền đọc cho tool SQL, dựng lại chỉ mục Qdrant của cả hai kho.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="public")
    ap.add_argument("--dst", default=os.environ.get("MY_SCHEMA", "my_receipts"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from app.db.store import ReceiptStore, check_schema_name
    src, dst = check_schema_name(a.src), check_schema_name(a.dst)
    assert src != dst
    store = ReceiptStore(schema=dst)                       # tạo schema + bảng nếu chưa có
    c = store.conn
    rows = c.execute(f"SELECT id, source_id, merchant, receipt_date, total FROM \"{src}\".receipts "
                     "WHERE source_id LIKE 'upload:%%' ORDER BY id").fetchall()
    for r in rows:
        print("  ", r)
    print(f"{len(rows)} hoá đơn tải lên trong {src}")
    if a.dry_run or not rows:
        return
    cols = [r[0] for r in c.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s "
                                    "AND table_name = 'receipts' ORDER BY ordinal_position", (src,)).fetchall()
            if r[0] != "id"]
    icols = [r[0] for r in c.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s "
                                     "AND table_name = 'receipt_items' ORDER BY ordinal_position", (src,)).fetchall()
             if r[0] not in ("id", "receipt_id")]
    cl, icl = ", ".join(f'"{x}"' for x in cols), ", ".join(f'"{x}"' for x in icols)
    moved = 0
    with c.transaction():
        for rid, *_ in rows:
            dup = c.execute(f'SELECT id FROM "{dst}".receipts WHERE image_hash = '
                            f'(SELECT image_hash FROM "{src}".receipts WHERE id = %s)', (rid,)).fetchone()
            if dup:
                new_id = dup[0]                            # đã có ở kho đích (chạy lại script) -> không chép trùng
            else:
                new_id = c.execute(f'INSERT INTO "{dst}".receipts ({cl}) SELECT {cl} FROM "{src}".receipts '
                                   "WHERE id = %s RETURNING id", (rid,)).fetchone()[0]
                c.execute(f'INSERT INTO "{dst}".receipt_items (receipt_id, {icl}) SELECT %s, {icl} '
                          f'FROM "{src}".receipt_items WHERE receipt_id = %s ORDER BY id', (new_id, rid))
                moved += 1
            c.execute(f'DELETE FROM "{src}".receipts WHERE id = %s', (rid,))   # receipt_items xoá theo CASCADE
    from app.db.sql_tool import ensure_readonly_role
    ensure_readonly_role(c, [src, dst])
    store.close()
    from app.agents.retriever import ReceiptIndex, load_receipts
    for sch in (src, dst):
        st = ReceiptStore(schema=sch)
        n = ReceiptIndex(sch).build(load_receipts(st.conn, sch))
        st.close()
        print(f"Chỉ mục Qdrant {sch}: {n} hoá đơn")
    print(f"Đã chuyển {moved} hoá đơn {src} -> {dst}")


if __name__ == "__main__":
    main()
