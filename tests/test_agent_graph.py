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


def test_ollama_extractor_strict_schema_and_text_prompt():
    import json as _json

    import pytest
    from pydantic import ValidationError

    from app.agents.extractor import RETRY_TEXT, SYSTEM_TEXT, _strict_schema
    sch = _strict_schema()
    props = sch.model_json_schema()["properties"]
    assert "bank_transfer" in _json.dumps(props["payment_method"])      # enum ràng buộc, không phải mô tả
    assert "ẢNH" not in SYSTEM_TEXT and "ẢNH" not in RETRY_TEXT          # model chỉ có văn bản OCR
    with pytest.raises(ValidationError):
        sch.model_validate({"payment_method": "CK ngân hàng"})


def test_make_extractor_follows_provider(monkeypatch):
    from app.agents.extractor import MultimodalExtractor, OllamaExtractor, make_extractor, model_labels
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b-instruct-q4_K_M")
    monkeypatch.setenv("OLLAMA_EXTRACT_MODEL", "qwen-receipt-sft")
    ex = make_extractor()
    assert isinstance(ex, OllamaExtractor) and ex.model == "qwen-receipt-sft"
    assert model_labels() == {"provider": "ollama", "extract_model": "qwen-receipt-sft",
                              "chat_model": "qwen2.5:7b-instruct-q4_K_M"}
    assert isinstance(make_extractor("gemini"), MultimodalExtractor)


def test_extractor_choices_and_vlm_adapter(monkeypatch):
    from app.agents import extractor as E
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    ch = E.extractor_choices()
    assert list(ch)[0] == "ollama" and {"qwen-vl-3b", "vintern-1b"} <= set(ch)
    calls = []

    class FakeVLM:
        model = "fake"

        def extract(self, path):
            calls.append(path)
            return {"total": 1000}, {"latency": 0.1}
    monkeypatch.setitem(E._GPU_SLOT, "vintern-1b", FakeVLM())
    ex = E.make_extractor_by_key("vintern-1b")
    assert ex.extract("a.jpg", "ocr bỏ qua", feedback=({}, ["x"])) == ({"total": 1000}, {"latency": 0.1})
    assert calls == ["a.jpg"]


def test_repair_items_uses_only_printed_numbers():
    from app.agents.repair import repair_items
    ocr = """Tên hàng            Đ.giá  SL        TT
Sữa tươi đường đen      28,000   1    28,000
Lipton gỗ            40,000   7    40,000
Trà đá          2    10,000
Bánh mì   2 x 15.000    30.000"""
    r = {"items": [{"name": "Sữa tươi đường đen", "qty": 1, "unit_price": None, "line_total": 28000},
                   {"name": "Lipton gỗ", "qty": 7, "unit_price": None, "line_total": 40000},
                   {"name": "Trà đá", "qty": 2, "unit_price": None, "line_total": 10000},
                   {"name": "Bánh mì", "qty": 2, "unit_price": None, "line_total": 30000}]}
    fixed, notes = repair_items(r, ocr)
    it = fixed["items"]
    assert it[0]["unit_price"] == 28000                       # cột Đ.giá có in
    assert it[1]["qty"] == 1 and it[1]["unit_price"] == 40000  # SL đọc nhầm 1 -> 7
    assert it[2]["unit_price"] is None                         # không in đơn giá -> KHÔNG tự chia 10000/2
    assert it[3]["unit_price"] == 15000
    assert repair_items(r, None) == (r, [])                    # VLM: không có OCR -> giữ nguyên


def test_repair_items_wrapped_names_and_qty_column():
    from app.agents.repair import repair_items
    ocr = """Tên hàng    SL   Đ.GIÁ  T.Tiền
Nước ép      2  36.000  72.000
dưa hấu
Cacao đá     1  31.000  31.000
Trà chanh    2  25.000  50.000
giã tay
Sinh tố      2  36.000  72.000
xoài
Số mặt hàng:            4
TỔNG CỘNG:          225.000"""
    r = {"items": [{"name": "Nước ép", "qty": 1, "unit_price": None, "line_total": 72000},
                   {"name": "Cacao đá", "qty": 1, "unit_price": 31000, "line_total": 31000},
                   {"name": "Trà chanh giã tay", "qty": 1, "unit_price": None, "line_total": 50000},
                   {"name": "Sinh tố xoài", "qty": 1, "unit_price": None, "line_total": 72000}]}
    it = repair_items(r, ocr)[0]["items"]
    assert [(i["name"], i["qty"], i["unit_price"]) for i in it] == [
        ("Nước ép dưa hấu", 2, 36000), ("Cacao đá", 1, 31000),
        ("Trà chanh giã tay", 2, 25000), ("Sinh tố xoài", 2, 36000)]
