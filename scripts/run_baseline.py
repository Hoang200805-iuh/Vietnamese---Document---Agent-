"""Chạy một cấu hình trích xuất trên một split, lưu dự đoán JSON + thời gian, rồi chấm điểm.

    python scripts/run_baseline.py --method rules --split dev           # Baseline A
    python scripts/run_baseline.py --method rules --split test --source mcocr
    python scripts/run_baseline.py --method vlm --split dev --limit 20     # Baseline B (ảnh -> Qwen2.5-VL local)
    python scripts/run_baseline.py --method vlm-hf --split dev --limit 20  # Baseline B bản GPU (transformers 4-bit)
    python scripts/run_baseline.py --method gemini --split dev --limit 20  # Baseline C (OCR -> Gemini)

Dự đoán: outputs/preds/<method>/<id>.json ; thời gian từng ảnh: _timings.json ; token từng ảnh: _meta.json
Báo cáo: outputs/reports/<method>_<split>[_<source>].json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from app.dataset import load_split  # noqa: E402
from app.schemas import Receipt  # noqa: E402
from eval.extraction import evaluate, print_report  # noqa: E402


def make_extractor(method: str):
    """Trả về hàm (Sample) -> (dict dự đoán, giây xử lý thật, meta). Latency lấy từ lần chạy
    thật đầu tiên (lưu trong cache) nên chạy lại từ cache vẫn báo đúng thời gian."""
    from app.ocr.engine import OCREngine
    ocr = OCREngine()
    if method == "rules":
        from app.baselines.rules import extract

        def run(sample):
            r = ocr.run(sample.image_path)
            t = time.perf_counter()
            pred = extract(r.text)
            return pred, r.timings.get("total", 0.0) + (time.perf_counter() - t), {}
        return run
    if method == "gemini":
        from app.baselines.llm import GeminiExtractor
        from app.cache import file_hash
        llm = GeminiExtractor()
        print(f"Model: {llm.model}")

        def run(sample):
            r = ocr.run(sample.image_path)
            pred, meta = llm.extract(r.text, file_hash(sample.image_path))
            return pred, r.timings.get("total", 0.0) + meta["latency"], meta
        return run
    if method == "ollama":
        # Baseline C với model mở tự host: CÙNG prompt, CÙNG văn bản OCR, chỉ đổi Gemini -> Qwen2.5-7B
        from app.baselines.llm import SYSTEM, _Receipt
        from app.llm.ollama import OllamaJSON
        llm = OllamaJSON(namespace="llm_ollama")
        print(f"Model: {llm.model}")

        def run(sample):
            r = ocr.run(sample.image_path)
            pred, meta = llm.generate(SYSTEM, f"Văn bản OCR của hoá đơn:\n<<<\n{r.text}\n>>>", _Receipt)
            return pred, r.timings.get("total", 0.0) + meta["latency"], meta
        return run
    if method == "vlm":
        from app.baselines.vlm import OllamaVLMExtractor
        vlm = OllamaVLMExtractor()
        print(f"Model: {vlm.model}")

        def run(sample):
            pred, meta = vlm.extract(sample.image_path)
            return pred, meta["latency"], meta
        return run
    if method == "vlm-hf":
        from app.baselines.vlm_hf import HFVLMExtractor
        vlm = HFVLMExtractor()
        print(f"Model: {vlm.model}")

        def run(sample):
            pred, meta = vlm.extract(sample.image_path)
            return pred, meta["latency"], meta
        return run
    if method == "vintern":
        from app.baselines.vintern import VinternExtractor
        vlm = VinternExtractor()
        print(f"Model: {vlm.model}")

        def run(sample):
            pred, meta = vlm.extract(sample.image_path)
            return pred, meta["latency"], meta
        return run
    raise SystemExit(f"Chưa hỗ trợ method {method!r}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--source", choices=["synth", "web", "mcocr"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    samples = [s for s in load_split(a.split, a.source) if s.has_label][: a.limit]
    out_dir = ROOT / "outputs" / "preds" / a.method
    out_dir.mkdir(parents=True, exist_ok=True)
    timings_path = out_dir / "_timings.json"
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}
    meta_path = out_dir / "_meta.json"   # token vào/ra từng ảnh -> tính chi phí theo nguồn ảnh
    metas = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    run = make_extractor(a.method)
    invalid = 0
    tokens = {"in": 0, "out": 0, "calls": 0}
    for i, s in enumerate(samples, 1):
        pred, secs, meta = run(s)
        if "in_tokens" in meta:
            tokens["in"] += meta["in_tokens"]; tokens["out"] += meta["out_tokens"]; tokens["calls"] += 1
            metas[s.id] = {"in_tokens": meta["in_tokens"], "out_tokens": meta["out_tokens"]}
        if "raw_schema_ok" in meta:
            metas.setdefault(s.id, {})["raw_schema_ok"] = meta["raw_schema_ok"]
        try:
            pred = Receipt.model_validate(pred).model_dump(mode="json")
        except Exception as e:  # noqa: BLE001 — output sai schema: lưu nguyên để eval tính là parse lỗi
            invalid += 1
            print(f"  ! {s.id}: output sai schema: {str(e).splitlines()[0]}")
        (out_dir / f"{s.id}.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
        timings[s.id] = round(secs, 3)
        if i % 25 == 0 or i == len(samples):
            print(f"  {i}/{len(samples)}")
    timings_path.write_text(json.dumps(timings, indent=1), encoding="utf-8")
    if metas:
        meta_path.write_text(json.dumps(metas, indent=1), encoding="utf-8")

    rep, _ = evaluate(samples, out_dir)
    lat = [timings[s.id] for s in samples]
    rep["latency_s"] = {"mean": round(statistics.mean(lat), 3), "p50": round(statistics.median(lat), 3),
                        "p95": round(sorted(lat)[math.ceil(0.95 * len(lat)) - 1], 3)}
    rep["invalid_outputs"] = invalid
    if tokens["calls"]:
        rep["llm_tokens"] = {**tokens, "in_per_doc": round(tokens["in"] / tokens["calls"]),
                             "out_per_doc": round(tokens["out"] / tokens["calls"])}
    print_report(rep, f"{a.method} | split={a.split}" + (f" | source={a.source}" if a.source else ""))
    print(f"Latency / ảnh: TB {rep['latency_s']['mean']}s  p50 {rep['latency_s']['p50']}s  p95 {rep['latency_s']['p95']}s")
    if "llm_tokens" in rep:
        t = rep["llm_tokens"]
        print(f"Token / ảnh: vào {t['in_per_doc']}  ra {t['out_per_doc']}  ({t['calls']} lời gọi)")
    rep_path = ROOT / "outputs" / "reports" / f"{a.method}_{a.split}{'_' + a.source if a.source else ''}.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
