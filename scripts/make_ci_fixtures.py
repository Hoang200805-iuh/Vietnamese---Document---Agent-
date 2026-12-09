"""Ghi lại (record) đầu vào/đầu ra model cho tập eval nhỏ chạy trong CI — CI không có API key, GPU, OCR.

    python scripts/make_ci_fixtures.py extract                 # 10 hoá đơn dev đầu tiên (đọc cache, không gọi API)
    python scripts/make_ci_fixtures.py qa --provider gemini    # 9 câu hỏi dev + kho nhãn gốc 140 hoá đơn

CI "phát lại" (replay) các output đã ghi qua CODE THẬT của agent: graph LangGraph, kiểm tra + retry,
phân loại, tool SQL (chạy SQL thật trên Postgres của CI, qua user chỉ đọc), cách chấm điểm.
-> phát hiện hồi quy khi sửa code agent/eval mà không tốn API. Không đo lại chất lượng model.
Chỉ dùng dữ liệu TỔNG HỢP (synth) và tập dev: không đưa ảnh/nhãn MC-OCR hay tập test vào repo.
Output: tests/fixtures/ci_extract.json, tests/fixtures/ci_qa.json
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

from app.cache import make_key  # noqa: E402
from app.dataset import load_split  # noqa: E402

OUT = ROOT / "tests" / "fixtures"
N_EXTRACT = 10


def llm_key(system: str, prompt: str, schema) -> str:
    """Khoá phát lại: KHÔNG gồm tên model -> fixture ghi bằng model nào cũng phát lại được."""
    return make_key(system, prompt, json.dumps(schema.model_json_schema(), sort_keys=True))


def record_extract() -> Path:
    from app.agents.extractor import MultimodalExtractor
    from app.agents.graph import build_extractor
    from app.ocr.engine import OCREngine

    ex, ocr = MultimodalExtractor(cache_only=True), OCREngine()
    samples = sorted((s for s in load_split("dev", "synth") if s.has_label), key=lambda s: s.id)[:N_EXTRACT]
    rows = []
    for s in samples:
        rec = {"id": s.id, "outputs": []}

        class RecOCR:
            def run(self, path):
                r = ocr.run(path)
                rec["ocr_text"] = r.text
                return r

        class RecLLM:
            def extract(self, image_path, ocr_text, feedback=None):
                pred, meta = ex.extract(image_path, ocr_text, feedback)
                rec["outputs"].append(pred)
                return pred, meta

        build_extractor(extractor=RecLLM(), ocr=RecOCR()).invoke({"image_path": str(s.image_path), "source_id": s.id})
        rec["label"] = s.load_label().model_dump(mode="json")
        rows.append(rec)
    path = OUT / "ci_extract.json"
    path.write_text(json.dumps({"model": ex.model, "samples": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} hoá đơn, {sum(len(r['outputs']) for r in rows)} lời gọi model -> {path}")
    return path


def record_qa(provider: str | None) -> Path:
    from app.agents.analyst import build_analyst
    from app.agents.retriever import ReceiptIndex
    from app.llm import make_llm
    from eval.qa import TODAY
    from eval.retrieval import load_questions
    from scripts.make_qa import CORPUS_SOURCE, CORPUS_SPLIT

    llm, index = make_llm("analyst", provider=provider, model_env="ANALYST_MODEL", cache_only=True), ReceiptIndex("qa_gold")
    calls, searches = {}, {}

    class RecLLM:
        def generate(self, system, prompt, schema):
            data, meta = llm.generate(system, prompt, schema)
            calls[llm_key(system, prompt, schema)] = data
            return data, meta

    class RecIndex:
        def search(self, query, k=5, mode="hybrid"):
            hits = index.search(query, k=k, mode=mode)
            searches[json.dumps([query, k, mode], ensure_ascii=False)] = hits
            return hits

    graph = build_analyst(llm=RecLLM(), index=RecIndex(), schema="qa_gold", today=TODAY)
    qs = load_questions("dev")
    for q in qs:
        graph.invoke({"question": q["question"]})
    corpus = [s.load_label().model_dump(mode="json") | {"source_id": s.id}
              for s in load_split(CORPUS_SPLIT, CORPUS_SOURCE) if s.has_label]
    path = OUT / "ci_qa.json"
    path.write_text(json.dumps({"model": llm.model, "questions": qs, "llm_calls": calls, "searches": searches,
                                "corpus": corpus}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"{len(qs)} câu hỏi, {len(calls)} lời gọi LLM, {len(searches)} lần tìm kiếm, "
          f"kho {len(corpus)} hoá đơn ({llm.model}) -> {path}")
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "qa"])
    ap.add_argument("--provider", choices=["gemini", "ollama"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    record_extract() if a.what == "extract" else record_qa(a.provider)


if __name__ == "__main__":
    main()
