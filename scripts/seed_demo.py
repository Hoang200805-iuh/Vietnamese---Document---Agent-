"""Kho hoá đơn mẫu cho demo công khai (schema "demo", chỉ đọc qua tool SQL).

    python scripts/seed_demo.py --export     # (máy dev) nhãn 140 hoá đơn TỔNG HỢP tập dev -> data/demo/receipts.json
    python scripts/seed_demo.py              # (lúc khởi động container) nạp vào Postgres + Qdrant nếu chưa có

Chỉ dùng hoá đơn tổng hợp (không có người thật); không đưa ảnh/nhãn MC-OCR lên demo.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

DEMO = ROOT / "data" / "demo" / "receipts.json"
SCHEMA = "demo"


def export() -> None:
    from app.dataset import load_split
    rows = [{"source_id": s.id, **s.load_label().model_dump(mode="json")}
            for s in load_split("dev", "synth") if s.has_label]
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    DEMO.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(rows)} hoá đơn -> {DEMO}")


def seed(force: bool = False) -> None:
    from app.agents.retriever import ReceiptIndex, load_receipts
    from app.db.sql_tool import ensure_readonly_role
    from app.db.store import ReceiptStore
    store = ReceiptStore(schema=SCHEMA, auto_canonicalize=False)
    n = store.conn.execute("SELECT count(*) FROM receipts").fetchone()[0]
    if n and not force:
        print(f"Kho demo đã có {n} hoá đơn")
    else:
        store.clear()
        for r in json.loads(DEMO.read_text(encoding="utf-8")):
            sid = r.pop("source_id")
            store.save({"image_path": f"{sid}.jpg", "image_hash": sid, "source_id": sid, "receipt": r,
                        "attempts": [{}], "errors": [], "needs_review": False, "category_source": "label"})
        store.canonicalize_merchants()
        n = store.conn.execute("SELECT count(*) FROM receipts").fetchone()[0]
        print(f"Nạp {n} hoá đơn vào schema {SCHEMA}")
    idx = ReceiptIndex(SCHEMA)
    if force or not idx.client.collection_exists(idx.collection):
        print(f"Qdrant: {idx.build(load_receipts(store.conn, SCHEMA))} điểm")
    ensure_readonly_role(store.conn, [SCHEMA])
    store.close()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--force", action="store_true", help="nạp lại từ đầu")
    a = ap.parse_args()
    export() if a.export else seed(a.force)


if __name__ == "__main__":
    main()
