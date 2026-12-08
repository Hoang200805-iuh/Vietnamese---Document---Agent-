"""Dựng kho hỏi đáp cho eval tuần 4: Postgres (2 schema) + Qdrant + user chỉ đọc cho tool SQL.

    docker compose up -d postgres qdrant
    python scripts/build_qa_db.py                # cả 2 bản
    python scripts/build_qa_db.py --only gold

Hai bản của CÙNG kho 140 hoá đơn (dev/synth, xem scripts/make_qa.py):
- qa_agent: dữ liệu do Extractor agent trích xuất (đọc từ cache, không gọi API) -> eval end-to-end.
- qa_gold : nhãn gốc -> "oracle", tách lỗi hỏi đáp khỏi lỗi trích xuất.
Mỗi bản có collection Qdrant riêng: receipts_qa_agent, receipts_qa_gold.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from app.agents.retriever import ReceiptIndex, load_receipts  # noqa: E402
from app.dataset import load_split  # noqa: E402
from app.db.sql_tool import ensure_readonly_role  # noqa: E402
from app.db.store import ReceiptStore  # noqa: E402
from scripts.make_qa import CORPUS_SOURCE, CORPUS_SPLIT  # noqa: E402

SCHEMAS = {"agent": "qa_agent", "gold": "qa_gold"}


def states_gold(samples):
    for s in samples:
        r = s.load_label().model_dump(mode="json")
        yield {"image_path": str(s.image_path), "source_id": s.id, "receipt": r, "attempts": [{}],
               "errors": [], "needs_review": False, "category_source": "label"}


def states_agent(samples):
    from app.agents.extractor import MultimodalExtractor
    from app.agents.graph import build_extractor
    graph = build_extractor(extractor=MultimodalExtractor(cache_only=True))
    for s in samples:
        yield graph.invoke({"image_path": str(s.image_path), "source_id": s.id})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(SCHEMAS))
    a = ap.parse_args()
    samples = [s for s in load_split(CORPUS_SPLIT, CORPUS_SOURCE) if s.has_label]
    kinds = [a.only] if a.only else list(SCHEMAS)
    for kind in kinds:
        schema = SCHEMAS[kind]
        store = ReceiptStore(schema=schema, auto_canonicalize=False)
        store.clear()
        gen = states_gold(samples) if kind == "gold" else states_agent(samples)
        n = sum(store.save(st) is not None for st in gen)
        n_merchants = store.canonicalize_merchants()
        rows = load_receipts(store.conn, schema)
        k = ReceiptIndex(schema).build(rows)
        print(f"{schema}: {n} hoá đơn ({n_merchants} cửa hàng sau chuẩn hoá tên) vào Postgres, "
              f"{k} điểm vào Qdrant (receipts_{schema})")
        store.close()
    admin = ReceiptStore()
    granted = [*SCHEMAS.values(), "public"]          # public: dữ liệu người dùng cho /chat
    ensure_readonly_role(admin.conn, granted)
    admin.close()
    print("User chỉ đọc docai_ro: SELECT trên receipts, receipt_items của", ", ".join(granted))


if __name__ == "__main__":
    main()
