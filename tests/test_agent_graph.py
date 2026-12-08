"""Extractor agent (LangGraph) với model/OCR giả: vòng retry, chọn lần thử tốt nhất, needs_review, phân loại."""
from types import SimpleNamespace

from app.agents.category import classify, keyword_category
from app.agents.graph import build_extractor, validate_receipt
from app.db.store import row_params

GOOD = {"merchant": "Cà phê Mộc", "date": "2026-11-12", "items": [
    {"name": "Bạc xỉu", "qty": 2, "unit_price": 25000, "line_total": 50000}],
    "subtotal": 50000, "discount": 0, "total": 50000, "payment_method": "cash", "category": "food_and_drink"}
BAD_TOTAL = {**GOOD, "total": 500000}           # đọc thừa 1 chữ số 0 -> lệch tổng


class FakeLLM:
    def __init__(self, outputs):
        self.outputs, self.feedbacks = list(outputs), []

    def extract(self, image_path, ocr_text, feedback=None):
        self.feedbacks.append(feedback)
        return self.outputs.pop(0), {"latency": 1.0, "in_tokens": 100, "out_tokens": 50}


class FakeOCR:
    def run(self, path):
        return SimpleNamespace(text="CA PHE MOC\nBac xiu 2 50.000\nTONG 50.000", timings={"total": 0.5})


def run(outputs, retries=2):
    llm = FakeLLM(outputs)
    out = build_extractor(extractor=llm, ocr=FakeOCR(), max_retries=retries).invoke({"image_path": "x.jpg"})
    return out, llm


def test_no_retry_when_first_attempt_is_consistent():
    out, llm = run([GOOD])
    assert len(out["attempts"]) == 1 and out["errors"] == [] and not out["needs_review"]
    assert out["receipt"]["total"] == 50000 and llm.feedbacks == [None]
    assert out["ocr_text"].startswith("CA PHE") and out["ocr_seconds"] == 0.5


def test_retry_fixes_error_and_passes_feedback():
    out, llm = run([BAD_TOTAL, GOOD])
    assert len(out["attempts"]) == 2 and out["receipt"]["total"] == 50000 and not out["needs_review"]
    prev, errs = llm.feedbacks[1]
    assert prev["total"] == 500000 and any("total" in e for e in errs)


def test_gives_up_after_max_retries_and_flags_review():
    out, llm = run([BAD_TOTAL] * 5, retries=2)
    assert len(out["attempts"]) == 3 and out["needs_review"] and out["errors"]
    assert len(llm.outputs) == 2                       # không gọi quá 1 + 2 lần


def test_retries_zero_is_single_call():
    out, _ = run([BAD_TOTAL], retries=0)
    assert len(out["attempts"]) == 1 and out["needs_review"]


def test_keeps_best_attempt_when_retry_gets_worse():
    worse = {**BAD_TOTAL, "subtotal": 7, "items": []}     # 2 lỗi thay vì 1
    out, _ = run([BAD_TOTAL, worse, worse])
    assert out["receipt"]["total"] == 500000 and len(out["errors"]) == 1


def test_validate_receipt_reports_bad_json_and_schema():
    assert validate_receipt({"_parse_error": "!!!"})[1] == ["Output không phải JSON hợp lệ."]
    clean, errs = validate_receipt({**GOOD, "items": [{"name": "x", "qty": 0, "line_total": 5}]})
    assert clean["items"] == [] and any("sai định dạng" in e for e in errs)


def test_category_model_then_keywords_then_default():
    assert classify(GOOD) == ("food_and_drink", "model")
    assert classify({**GOOD, "category": None, "merchant": "SIÊU THỊ CO.OP MART"}) == ("groceries", "keywords")
    assert classify({**GOOD, "category": "abc", "merchant": "Cong ty ABC", "items": []}) == ("other", "default")
    assert keyword_category("CÀ PHÊ HIGHLANDS", []) == "food_and_drink"
    assert keyword_category("CA PHÊ", []) == "food_and_drink"     # chịu được sai dấu OCR


def test_row_params(tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(b"abc")
    out, _ = run([BAD_TOTAL] * 3)
    p = row_params({**out, "image_path": str(img), "source_id": "synth_0001"})
    assert p["total"] == 500000 and p["needs_review"] and p["attempts"] == 3
    assert p["category"] == "food_and_drink" and p["source_id"] == "synth_0001" and len(p["image_hash"]) == 64


def test_merchant_clusters_merges_ocr_variants_only():
    from app.db.store import merchant_clusters
    m = merchant_clusters({"Bún Bò Huế O Thoa": 15, "Bún Bò Huế 0 Thoa": 2, "SIÊU THỊ MINI AN PHÚ": 13,
                           "QUÁN LẦU BẾP LỪA": 1, "Quán Lẩu Bếp Lửa": 5, "Cà Phê Phố Cũ": 3,
                           "Quán Phở Hương Cũ": 5, "Minimart Ngã Tư": 6, "Mart Xanh Phú Mỹ": 7})
    assert m["Bún Bò Huế 0 Thoa"] == "Bún Bò Huế O Thoa" and m["QUÁN LẦU BẾP LỪA"] == "Quán Lẩu Bếp Lửa"
    assert m["SIÊU THỊ MINI AN PHÚ"] == "Siêu Thị Mini An Phú"          # in hoa toàn bộ -> viết hoa chữ đầu
    assert len(set(m.values())) == 7                                     # 9 tên, 7 cửa hàng: không gộp nhầm
