"""Eval tập con trong CI: phát lại output model đã ghi (scripts/make_ci_fixtures.py) qua code THẬT của agent.

- Trích xuất: 10 hoá đơn dev -> graph LangGraph (kiểm tra, retry, chọn lần thử, phân loại) -> chấm F1.
- Hỏi đáp: 9 câu dev -> Analyst (router, tool SQL chạy SQL thật trên Postgres qua user chỉ đọc, trả lời,
  lọc trích dẫn) -> chấm theo luật. Cần Postgres (CI có service container), không có thì bỏ qua.
Ngưỡng = kết quả lúc ghi fixture trừ một khoảng nhỏ: code agent/eval đổi làm tụt điểm -> CI đỏ.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents.graph import build_extractor
from app.schemas import Receipt
from eval.extraction import aggregate, score_document

FIX = Path(__file__).parent / "fixtures"
MIN_F1, MIN_TOTAL_EM = 0.95, 0.90
MIN_QA_ACC = 0.75


class ReplayExtractor:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def extract(self, image_path, ocr_text, feedback=None):
        assert self.outputs, "agent gọi model nhiều hơn lúc ghi fixture (logic retry đã đổi?)"
        return self.outputs.pop(0), {"latency": 0.0, "in_tokens": 0, "out_tokens": 0}


class ReplayOCR:
    def __init__(self, text):
        self.text = text

    def run(self, path):
        return SimpleNamespace(text=self.text, timings={"total": 0.0})


def test_extraction_subset_meets_threshold():
    fx = json.loads((FIX / "ci_extract.json").read_text(encoding="utf-8"))
    results, retried = [], 0
    for s in fx["samples"]:
        llm = ReplayExtractor(s["outputs"])
        out = build_extractor(extractor=llm, ocr=ReplayOCR(s["ocr_text"])).invoke({"image_path": f"{s['id']}.jpg"})
        assert not llm.outputs, f"{s['id']}: agent gọi model ít hơn lúc ghi fixture"
        retried += len(s["outputs"]) > 1
        pred = Receipt.model_validate(out["receipt"]) if out.get("receipt") else None
        results.append(score_document(s["id"], Receipt.model_validate(s["label"]), pred))
    rep = aggregate(results)
    assert retried >= 1                                   # tập con có đi qua nhánh retry
    assert rep["field_f1_micro"] >= MIN_F1, rep["field_f1_micro"]
    assert rep["total_exact_match"] >= MIN_TOTAL_EM, rep["total_exact_match"]


# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qa_db():
    path = FIX / "ci_qa.json"
    if not path.exists():
        pytest.skip("chưa ghi fixture hỏi đáp (scripts/make_ci_fixtures.py qa)")
    fx = json.loads(path.read_text(encoding="utf-8"))
    try:
        from app.db.sql_tool import SQLTool, ensure_readonly_role
        from app.db.store import ReceiptStore
        store = ReceiptStore(schema="qa_ci", auto_canonicalize=False)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Không kết nối được Postgres: {e}")
    store.clear()
    for r in fx["corpus"]:
        r = dict(r)
        sid = r.pop("source_id")
        store.save({"image_path": f"{sid}.jpg", "image_hash": sid, "source_id": sid, "receipt": r,
                    "attempts": [{}], "errors": [], "needs_review": False, "category_source": "label"})
    store.canonicalize_merchants()
    ensure_readonly_role(store.conn, ["qa_ci"])
    yield fx, SQLTool("qa_ci")
    store.close()


def test_qa_subset_meets_threshold(qa_db):
    from app.agents.analyst import build_analyst
    from app.cache import make_key
    from eval.qa import TODAY, score_answer

    fx, sql_tool = qa_db

    class ReplayLLM:
        model = fx["model"]

        def generate(self, system, prompt, schema):
            key = make_key(system, prompt, json.dumps(schema.model_json_schema(), sort_keys=True))
            assert key in fx["llm_calls"], "prompt khác lúc ghi fixture (prompt hoặc kết quả tool đã đổi?)"
            return fx["llm_calls"][key], {"latency": 0.0, "in_tokens": 0, "out_tokens": 0}

    class ReplayIndex:
        def search(self, query, k=5, mode="hybrid"):
            return fx["searches"][json.dumps([query, k, mode], ensure_ascii=False)]

    graph = build_analyst(llm=ReplayLLM(), sql_tool=sql_tool, index=ReplayIndex(), schema="qa_ci", today=TODAY)
    merchants = sorted({r["merchant"] for r in fx["corpus"]})
    ok = [score_answer(q, graph.invoke({"question": q["question"]})["answer"], merchants) for q in fx["questions"]]
    assert sum(ok) / len(ok) >= MIN_QA_ACC, f"{sum(ok)}/{len(ok)}"
