"""Recall@k của retriever (BM25 / dense / hybrid) trên bộ câu hỏi data/qa_questions.jsonl.

    python -m eval.retrieval --split test                 # kho qa_agent (dữ liệu agent trích xuất)
    python -m eval.retrieval --split test --schema qa_gold

Chỉ chấm câu tra cứu (lookup) và ngữ nghĩa (semantic) — câu tính toán cần SQL, không phải tìm kiếm.
recall@k của 1 câu = |hoá đơn liên quan ∩ top-k| / min(k, số hoá đơn liên quan)
(câu có 20 hoá đơn liên quan thì lấy đủ 5 hoá đơn đúng trong top-5 là đạt 1.0).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QA_PATH = ROOT / "data" / "qa_questions.jsonl"
TYPES = ("lookup", "semantic")


def load_questions(split: str | None = None) -> list[dict]:
    qs = [json.loads(line) for line in QA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [q for q in qs if split is None or q["split"] == split]


def recall_at_k(relevant: list[str], retrieved: list[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(retrieved[:k])) / min(k, len(rel)) if rel else 0.0


def evaluate(questions: list[dict], index, k: int = 5, modes=("bm25", "dense", "hybrid")) -> dict:
    per = defaultdict(lambda: defaultdict(list))      # mode -> type -> [recall]
    detail = []
    for q in questions:
        if q["type"] not in TYPES or not q["relevant_ids"]:
            continue
        row = {"id": q["id"], "type": q["type"]}
        for mode in modes:
            got = [h["source_id"] for h in index.search(q["question"], k=k, mode=mode)]
            r = recall_at_k(q["relevant_ids"], got, k)
            per[mode][q["type"]].append(r)
            per[mode]["all"].append(r)
            row[mode] = round(r, 3)
        detail.append(row)
    summary = {mode: {t: round(statistics.mean(v), 3) for t, v in d.items()} for mode, d in per.items()}
    counts = {t: len(v) for t, v in per[modes[0]].items()}
    return {"k": k, "n": counts, "recall": summary, "per_question": detail}


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.stdout.reconfigure(encoding="utf-8")
    from app.agents.retriever import ReceiptIndex
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--schema", default="qa_agent", choices=["qa_agent", "qa_gold"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    rep = evaluate(load_questions(a.split), ReceiptIndex(a.schema), a.k)
    print(f"== Recall@{a.k} | split={a.split} | kho={a.schema} | số câu: {rep['n']}")
    print(f"{'Chế độ':<8} " + " ".join(f"{t:>9}" for t in (*TYPES, "all")))
    for mode, d in rep["recall"].items():
        print(f"{mode:<8} " + " ".join(f"{d.get(t, 0):>9.3f}" for t in (*TYPES, "all")))
    out = ROOT / "outputs" / "reports" / f"retrieval_{a.split}_{a.schema}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
