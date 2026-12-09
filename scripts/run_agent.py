"""Chạy Extractor agent (LangGraph) trên một split, lưu dự đoán + latency + token + số lần thử, rồi chấm điểm.

    python scripts/run_agent.py --split dev                         # agent đầy đủ: ảnh + OCR, 2 lần thử lại
    python scripts/run_agent.py --split dev --retries 0             # ablation: tắt vòng retry
    python scripts/run_agent.py --split dev --no-image              # ablation: chỉ OCR (không gửi ảnh)
    python scripts/run_agent.py --split dev --save-db               # đồng thời lưu vào Postgres

Thư mục dự đoán: outputs/preds/<name>/ (mặc định agent, agent-r0, agent-noimg-r2...), cùng định dạng với
scripts/run_baseline.py nên scripts/report_baselines.py --config eval/configs/week3.yaml đọc được.
_meta.json thêm: attempts (số lần gọi model), needs_review, errors_left, category_source.
Latency / ảnh = OCR + tổng thời gian mọi lần gọi model (lấy từ lần chạy thật đầu tiên, lưu trong cache).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from app.agents.extractor import MultimodalExtractor  # noqa: E402
from app.agents.graph import build_extractor  # noqa: E402
from app.dataset import load_split  # noqa: E402
from eval.extraction import evaluate, print_report  # noqa: E402


class LockedOCR:
    """OCREngine không chắc an toàn đa luồng khi phải chạy model -> khoá lại (ảnh đã cache thì rất nhanh)."""

    def __init__(self):
        from app.ocr.engine import OCREngine
        self.engine, self.lock = OCREngine(), threading.Lock()

    def run(self, path):
        with self.lock:
            return self.engine.run(path)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--source", choices=["synth", "web", "mcocr"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--no-image", action="store_true", help="chỉ gửi văn bản OCR (ablation)")
    ap.add_argument("--save-db", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="không gọi API; liệt kê hoá đơn còn thiếu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--provider", default="gemini", choices=["gemini", "ollama"],
                    help="ollama: Qwen2.5-7B tự host, chỉ văn bản OCR, schema chặt (OLLAMA_URL, OLLAMA_MODEL)")
    ap.add_argument("--name", help="tên thư mục dự đoán (mặc định tự đặt theo cấu hình)")
    ap.add_argument("--no-repair", action="store_true", help="tắt bước sửa dòng món theo OCR (ablation)")
    a = ap.parse_args()

    name = a.name or ("agent" + ("-ollama" if a.provider == "ollama" else "-noimg" if a.no_image else "")
                      + (f"-r{a.retries}" if a.retries != 2 else ""))
    samples = [s for s in load_split(a.split, a.source) if s.has_label][: a.limit]
    out_dir = ROOT / "outputs" / "preds" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tp, mp = out_dir / "_timings.json", out_dir / "_meta.json"
    timings = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
    metas = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}

    store = None
    if a.save_db:
        from app.db.store import ReceiptStore
        store = ReceiptStore()
    if a.provider == "ollama":
        from app.agents.extractor import OllamaExtractor
        llm = OllamaExtractor(cache_only=a.cache_only)
    else:
        llm = MultimodalExtractor(use_image=not a.no_image, cache_only=a.cache_only)
    from app.tracing import flush, trace_request
    graph = build_extractor(extractor=llm, ocr=LockedOCR(), max_retries=a.retries, repair=not a.no_repair)
    print(f"{name}: model {llm.model} | ảnh {'có' if llm.use_image else 'không'} | retry tối đa {a.retries}"
          f" | {len(samples)} hoá đơn")

    def run(s):
        try:
            with trace_request(f"extract:{name}", input={"id": s.id}, metadata={"split": a.split}) as tr:
                st = graph.invoke({"image_path": str(s.image_path), "source_id": s.id})
                if tr is not None:
                    tr.update(output={"receipt": st["receipt"], "errors": st["errors"]})
            return s, st
        except Exception as e:  # noqa: BLE001 — API quá tải/hết quota: bỏ qua, chạy lại sau (đã cache phần xong)
            return s, e

    done, failed = 0, []
    db_lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as pool:
        for s, st in pool.map(run, samples):
            if isinstance(st, Exception):
                failed.append(s.id)
                print(f"  ! {s.id}: {type(st).__name__}: {str(st)[:120]}", flush=True)
                continue
            if store is not None:
                with db_lock:
                    st["db_id"] = store.save(st)
            att = st["attempts"]
            (out_dir / f"{s.id}.json").write_text(json.dumps(st["receipt"], ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
            timings[s.id] = round(st.get("ocr_seconds", 0.0) + sum(x["latency"] for x in att), 3)
            metas[s.id] = {"in_tokens": sum(x["in_tokens"] for x in att),
                           "out_tokens": sum(x["out_tokens"] for x in att),
                           "attempts": len(att), "needs_review": st["needs_review"],
                           "errors_left": st["errors"], "first_errors": att[0]["errors"],
                           "category_source": st.get("category_source")}
            done += 1
            if done % 25 == 0 or done == len(samples):
                print(f"  {done}/{len(samples)}", flush=True)
    tp.write_text(json.dumps(timings, indent=1), encoding="utf-8")
    mp.write_text(json.dumps(metas, indent=1, ensure_ascii=False), encoding="utf-8")
    if store is not None:
        store.close()
    flush()
    if failed:
        raise SystemExit(f"{len(failed)} hoá đơn lỗi API (chưa chấm điểm). Chạy lại đúng lệnh này: "
                         "phần đã xong lấy từ cache, chỉ gọi lại API cho phần còn thiếu.")

    rep, _ = evaluate(samples, out_dir)
    lat = [timings[s.id] for s in samples]
    ms = [metas[s.id] for s in samples]
    rep["latency_s"] = {"mean": round(statistics.mean(lat), 3), "p50": round(statistics.median(lat), 3),
                        "p95": round(sorted(lat)[math.ceil(0.95 * len(lat)) - 1], 3)}
    rep["agent"] = {
        "calls_per_doc": round(statistics.mean(m["attempts"] for m in ms), 3),
        "retried": sum(m["attempts"] > 1 for m in ms),
        "first_attempt_errors": sum(bool(m["first_errors"]) for m in ms),
        "needs_review": sum(m["needs_review"] for m in ms),
        "in_per_doc": round(statistics.mean(m["in_tokens"] for m in ms)),
        "out_per_doc": round(statistics.mean(m["out_tokens"] for m in ms)),
    }
    print_report(rep, f"{name} | split={a.split}" + (f" | source={a.source}" if a.source else ""))
    print(f"Latency / ảnh: TB {rep['latency_s']['mean']}s  p50 {rep['latency_s']['p50']}s  p95 {rep['latency_s']['p95']}s")
    ag = rep["agent"]
    print(f"Lời gọi model / ảnh: {ag['calls_per_doc']} | lần đầu có lỗi: {ag['first_attempt_errors']} | "
          f"có retry: {ag['retried']} | cần người kiểm tra: {ag['needs_review']} | "
          f"token vào/ra: {ag['in_per_doc']}/{ag['out_per_doc']}")
    rp = ROOT / "outputs" / "reports" / f"{name}_{a.split}{'_' + a.source if a.source else ''}.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
