"""Chạy Extractor agent với Qwen2.5-7B (Ollama, GPU) trên Colab — hướng 1 của tuần 5.

    python colab/run_agent_ollama.py --retries 2      # self-check + retry ≤ 2
    python colab/run_agent_ollama.py --retries 0
    python colab/run_agent_ollama.py --retries 0 --model qwen-receipt-sft --texts ocr_texts_dev.json   # bản fine-tune

Không chạy OCR: đọc văn bản OCR đã tính sẵn trên máy dev (ocr_texts.json trong gói) để đầu vào giống hệt từng byte.
Chạy CÙNG graph LangGraph + OllamaExtractor của repo; mọi lời gọi model ghi vào cache .cache/agent_ollama/ (khoá
không phụ thuộc máy) -> mang cache về máy dev, chấm điểm bằng scripts/run_agent.py --provider ollama --cache-only.
Chạy lại sau khi bị ngắt: lời gọi đã có trong cache được bỏ qua.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--limit", type=int, help="chỉ chạy N hoá đơn đầu (thử nhanh)")
    ap.add_argument("--texts", default="ocr_texts.json", help="file văn bản OCR {id: text} trong gói")
    ap.add_argument("--model", help="tên model Ollama (mặc định OLLAMA_MODEL / qwen2.5:7b-instruct-q4_K_M)")
    a = ap.parse_args()

    from app.agents.extractor import OllamaExtractor
    from app.agents.graph import build_extractor

    texts = json.loads((ROOT / a.texts).read_text(encoding="utf-8"))
    texts = dict(sorted(texts.items())[: a.limit])

    class CachedOCR:
        def run(self, path):
            return SimpleNamespace(text=texts[Path(path).stem], timings={"total": 0.0})

    ex = OllamaExtractor(model=a.model)
    graph = build_extractor(extractor=ex, ocr=CachedOCR(), max_retries=a.retries)
    print(f"model {ex.model} | retry tối đa {a.retries} | {len(texts)} hoá đơn", flush=True)
    t0, calls = time.time(), 0
    for i, rid in enumerate(sorted(texts), 1):
        st = graph.invoke({"image_path": f"{rid}.jpg", "source_id": rid})
        calls += len(st["attempts"])
        if i % 10 == 0 or i == len(texts):
            print(f"  {i}/{len(texts)}  {calls} lời gọi  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
