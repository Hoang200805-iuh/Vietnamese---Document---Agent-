"""Answer accuracy của Analyst agent trên data/qa_questions.jsonl, chia theo loại câu hỏi.

    python -m eval.qa --split test                    # kho qa_agent (end-to-end: ảnh -> agent -> DB -> trả lời)
    python -m eval.qa --split test --schema qa_gold   # oracle: dữ liệu nhãn gốc -> chỉ đo phần hỏi đáp
    python -m eval.qa --split test --judge            # thêm LLM-as-judge cho câu ngữ nghĩa
    python -m eval.qa --split test --cache-only       # không gọi API (kiểm tra phần nào còn thiếu)

Chấm theo luật (score_answer), đáp án đúng tính sẵn từ nhãn (scripts/make_qa.py):
- number / count: con số đúng xuất hiện CHÍNH XÁC trong câu trả lời ("1.250.000", "1,250,000", "1250000").
- date: ngày đúng xuất hiện (dd/mm/yyyy, d/m/yyyy, yyyy-mm-dd, "ngày d tháng m").  month: "tháng m".
- text: tên cửa hàng (so khớp bỏ dấu, không phân biệt hoa thường) / hình thức thanh toán (tên tiếng Việt).
- set: tập cửa hàng được nhắc tới == tập đúng (đủ và không thừa), dò trong danh sách mọi cửa hàng của kho.
Câu ngữ nghĩa thêm LLM-as-judge (--judge): báo cáo cả 2 cách chấm + tỉ lệ đồng ý.
Router: route == expected_tool (bỏ qua câu "any"). Trích dẫn: ít nhất 1 id trích dẫn thuộc relevant_ids.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.retrieval import load_questions  # noqa: E402

PAYMENT_VI = {"cash": ["tiền mặt"], "card": ["thẻ"], "bank_transfer": ["chuyển khoản"],
              "e_wallet": ["ví điện tử", "ví"]}
TODAY = date(2026, 12, 8)          # cố định để prompt (và cache) không đổi theo ngày chạy


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def numbers_in(text: str) -> set[int]:
    out = set()
    for m in re.findall(r"\d{1,3}(?:[.,  ]\d{3})+(?![\d])|\d+", text):
        out.add(int(re.sub(r"[.,  ]", "", m)))
    return out


def date_in(text: str, iso: str) -> bool:
    d = date.fromisoformat(iso)
    pats = [rf"\b0?{d.day}/0?{d.month}/{d.year}\b", rf"\b{iso}\b", rf"\b0?{d.day}/0?{d.month}\b",
            rf"ngày 0?{d.day} tháng 0?{d.month}\b", rf"\b0?{d.day}-0?{d.month}-{d.year}\b"]
    return any(re.search(p, text) for p in pats)


def mentioned(text: str, names: list[str]) -> set[str]:
    """Tên nào trong danh sách được nhắc tới (bỏ dấu). Tên dài hơn được ưu tiên: "Minimart Ngã Tư" không
    tính là nhắc "Mart ..." vì tên được khớp theo cụm từ đầy đủ."""
    t = f" {norm(text)} "
    return {n for n in names if f" {norm(n)} " in t}


def score_answer(q: dict, answer: str, all_merchants: list[str]) -> bool:
    gold, typ = q["answer"], q["answer_type"]
    if typ in ("number", "count"):
        return int(gold) in numbers_in(answer)
    if typ == "date":
        return date_in(answer, gold)
    if typ == "month":
        return re.search(rf"tháng 0?{int(gold)}\b", answer.lower()) is not None
    if typ == "text":
        if gold in PAYMENT_VI:
            return any(w in answer.lower() for w in PAYMENT_VI[gold])
        return bool(mentioned(answer, [gold]))
    if typ == "set":
        return mentioned(answer, all_merchants) == set(gold)
    raise ValueError(typ)


JUDGE_SYSTEM = """Bạn là giám khảo chấm câu trả lời của trợ lý chi tiêu. Cho câu hỏi, đáp án đúng và câu trả lời.
Câu trả lời ĐÚNG nếu nội dung khớp đáp án đúng: đủ các cửa hàng/ngày/số tiền cần thiết, không thêm cửa hàng sai.
Khác cách diễn đạt, viết hoa, thứ tự liệt kê thì vẫn đúng. Thiếu hoặc thừa 1 cửa hàng là SAI."""


def judge(llm, q: dict, answer: str) -> tuple[bool, str]:
    from pydantic import BaseModel

    class Verdict(BaseModel):
        correct: bool
        reason: str

    gold = ", ".join(q["answer"]) if isinstance(q["answer"], list) else str(q["answer"])
    data, _ = llm.generate(JUDGE_SYSTEM, f"Câu hỏi: {q['question']}\nĐáp án đúng: {gold}\nCâu trả lời: {answer}", Verdict)
    return bool(data.get("correct")), data.get("reason", "")


def corpus_merchants() -> list[str]:
    from scripts.make_qa import corpus
    return sorted({r["merchant"] for r in corpus()})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import warnings
    warnings.filterwarnings("ignore")
    from app.agents.analyst import build_analyst
    from app.llm import PROVIDERS, make_llm
    from app.tracing import flush, trace_request
    from app.llm.gemini import GeminiJSON
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--schema", default="qa_agent", choices=["qa_agent", "qa_gold"])
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"], help="chế độ retrieval")
    ap.add_argument("--provider", choices=PROVIDERS, help="LLM của Analyst (mặc định LLM_PROVIDER trong .env)")
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge cho câu ngữ nghĩa (luôn dùng Gemini)")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--ids", help="chỉ chạy các câu này, vd q01,q05")
    a = ap.parse_args()

    qs = load_questions(a.split)
    if a.ids:
        qs = [q for q in qs if q["id"] in a.ids.split(",")]
    llm = make_llm("analyst", provider=a.provider, model_env="ANALYST_MODEL", cache_only=a.cache_only)
    print(f"Analyst: {llm.model}")
    graph = build_analyst(llm=llm, schema=a.schema, today=TODAY, retrieve_mode=a.mode)
    judge_llm = GeminiJSON(namespace="judge", model_env="JUDGE_MODEL", cache_only=a.cache_only) if a.judge else None
    merchants = corpus_merchants()
    from app.db.sql_tool import SQLTool
    id2src = dict(SQLTool(a.schema).run("SELECT id, source_id FROM receipts LIMIT 1000")["rows"])

    results, failed = [], []
    for q in qs:
        try:
            t0 = time.perf_counter()
            with trace_request("qa", input={"id": q["id"], "question": q["question"]},
                               metadata={"split": a.split, "schema": a.schema, "model": llm.model}) as tr:
                st = graph.invoke({"question": q["question"]})
                if tr is not None:
                    tr.update(output={"answer": st.get("answer"), "route": st.get("route")})
            wall = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001 — hết quota / API lỗi: bỏ qua, chạy lại sau
            failed.append(q["id"])
            print(f"  ! {q['id']}: {type(e).__name__}: {str(e)[:150]}")
            continue
        ok = score_answer(q, st.get("answer", ""), merchants)
        cites = [id2src.get(c) for c in st.get("citations", [])]
        rec = {"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"],
               "answer": st.get("answer"), "correct": ok, "route": st.get("route"),
               "expected_tool": q["expected_tool"], "sql": st.get("sql"), "search_query": st.get("search_query"),
               "sql_errors": st.get("sql_errors") or [], "citations": cites,
               "citation_hit": bool(set(cites) & set(q["relevant_ids"])), "llm_calls": st.get("llm_calls"),
               "model": llm.model, "wall_seconds": round(wall, 3),
               "llm_seconds": (st.get("tokens") or {}).get("llm_seconds"),
               "in_tokens": (st.get("tokens") or {}).get("in"), "out_tokens": (st.get("tokens") or {}).get("out")}
        if judge_llm and q["type"] == "semantic":
            rec["judge_correct"], rec["judge_reason"] = judge(judge_llm, q, rec["answer"] or "")
        results.append(rec)
        print(f"  {q['id']} {'✓' if ok else '✗'} [{rec['route']}] {(rec['answer'] or '')[:90]}", flush=True)

    name = (f"qa_{a.split}_{a.schema}" + (f"_{a.mode}" if a.mode != "hybrid" else "")
            + ("_ollama" if getattr(llm, "provider", "gemini") == "ollama" else ""))
    out = ROOT / "outputs" / "qa" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    flush()
    if failed:
        raise SystemExit(f"{len(failed)} câu lỗi API (chưa chấm): {','.join(failed)} — chạy lại sau.")

    by = defaultdict(list)
    for r in results:
        by[r["type"]].append(r["correct"])
        by["all"].append(r["correct"])
    routed = [r for r in results if r["expected_tool"] != "any"]
    wrong_route = [r["id"] for r in routed if r["route"] != r["expected_tool"]]
    print(f"\n== Q&A | split={a.split} | kho={a.schema} | retrieval={a.mode} | {len(results)} câu")
    for t in ("lookup", "compute", "semantic", "all"):
        if by[t]:
            print(f"  {t:<9} accuracy {statistics.mean(by[t]):.3f}  ({sum(by[t])}/{len(by[t])})")
    print(f"  Router chọn sai tool: {len(wrong_route)}/{len(routed)} {wrong_route}")
    print(f"  Trích dẫn trúng hoá đơn liên quan: {sum(r['citation_hit'] for r in results)}/{len(results)}")
    print(f"  LLM / câu: {statistics.mean(r['llm_calls'] for r in results):.2f} lời gọi, "
          f"{statistics.mean(r['llm_seconds'] for r in results):.1f}s, "
          f"token vào/ra {statistics.mean(r['in_tokens'] for r in results):.0f}/{statistics.mean(r['out_tokens'] for r in results):.0f}")
    walls = sorted(r["wall_seconds"] for r in results)
    print(f"  Thời gian / câu (cả graph): p50 {statistics.median(walls):.1f}s, "
          f"p95 {walls[min(len(walls) - 1, int(0.95 * len(walls)))]:.1f}s")
    js = [r for r in results if "judge_correct" in r]
    if js:
        agree = sum(r["judge_correct"] == r["correct"] for r in js)
        print(f"  Ngữ nghĩa — LLM-as-judge: {sum(r['judge_correct'] for r in js)}/{len(js)} đúng; "
              f"đồng ý với chấm theo luật {agree}/{len(js)}")
    summary = {"split": a.split, "schema": a.schema, "mode": a.mode, "model": llm.model, "n": len(results),
               "accuracy": {t: round(statistics.mean(v), 3) for t, v in by.items()},
               "wrong_route": wrong_route, "citation_hit": sum(r["citation_hit"] for r in results)}
    (ROOT / "outputs" / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "reports" / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                              encoding="utf-8")


if __name__ == "__main__":
    main()
