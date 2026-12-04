"""Kiểm tra script chấm điểm bằng cách làm hỏng dự đoán có chủ đích."""
from app.schemas import Receipt
from eval.extraction import aggregate, score_document

GOLD = Receipt.model_validate({
    "merchant": "Cà Phê Gió Chiều", "date": "2026-11-12",
    "items": [{"name": "Bạc xỉu", "qty": 2, "unit_price": 35000, "line_total": 70000},
              {"name": "Bánh mì que pate", "qty": 1, "unit_price": 15000, "line_total": 15000},
              {"name": "Trà đào cam sả", "qty": 1, "unit_price": 45000, "line_total": 45000}],
    "subtotal": 130000, "discount": 10000, "total": 120000,
    "payment_method": "cash", "category": "food_and_drink",
})


def run(pred_dict):
    pred = None if pred_dict is None else Receipt.model_validate(pred_dict)
    return aggregate([score_document("x", GOLD, pred)])


def gold_dict():
    return GOLD.model_dump(mode="json")


def test_identical_is_perfect():
    rep = run(gold_dict())
    assert rep["field_f1_micro"] == 1.0 and rep["total_exact_match"] == 1.0 and rep["perfect_docs"] == 1.0


def test_formatting_differences_still_match():
    # Tự kiểm tra #1: "150.000đ" và "150000" phải được coi là bằng nhau -> cần chuẩn hoá trước khi so
    d = gold_dict()
    d.update(total="120.000đ", subtotal="130,000 VND", date="12/11/2026", merchant="CÀ PHÊ GIÓ CHIỀU")
    assert run(d)["field_f1_micro"] == 1.0


def test_missing_item_lowers_recall_not_precision():
    # Tự kiểm tra #2: bỏ sót 1 dòng món -> recall giảm, precision giữ nguyên
    d = gold_dict()
    d["items"] = d["items"][:2]
    m = run(d)["per_field"]["items.line_total"]
    assert m["precision"] == 1.0 and m["recall"] < 1.0


def test_hallucinated_item_lowers_precision_not_recall():
    d = gold_dict()
    d["items"].append({"name": "Bánh flan", "qty": 1, "unit_price": 20000, "line_total": 20000})
    m = run(d)["per_field"]["items.name"]
    assert m["recall"] == 1.0 and m["precision"] < 1.0


def test_wrong_total_counts_fp_and_fn():
    d = gold_dict()
    d["total"] = 130000
    rep = run(d)
    assert rep["total_exact_match"] == 0.0
    assert rep["per_field"]["total"]["fp"] == 1 and rep["per_field"]["total"]["fn"] == 1


def test_small_ocr_accent_error_tolerated_but_big_error_not():
    d = gold_dict()
    d["items"][2]["name"] = "Tra đào cam sả"           # mất 1 dấu: vẫn khớp (fuzzy)
    assert run(d)["per_field"]["items.name"]["f1"] == 1.0
    d["items"][2]["name"] = "Trà sữa trân châu"        # sai món: không khớp
    assert run(d)["per_field"]["items.name"]["f1"] < 1.0


def test_hallucinated_merchant_is_false_positive():
    gold = GOLD.model_copy(update={"merchant": None})
    rep = aggregate([score_document("x", gold, GOLD)])
    assert rep["per_field"]["merchant"]["fp"] == 1


def test_unparseable_prediction_is_all_fn():
    rep = run(None)
    assert rep["parse_failures"] == 1 and rep["field_recall_micro"] == 0.0 and rep["total_exact_match"] == 0.0


def test_item_order_does_not_matter():
    d = gold_dict()
    d["items"] = list(reversed(d["items"]))
    assert run(d)["field_f1_micro"] == 1.0


def test_partial_annotation_ignores_unlabeled_fields():
    # nhãn MC-OCR chỉ có merchant/date/total: món hàng, thanh toán... của dự đoán không bị tính FP
    gold = Receipt.model_validate({"merchant": "VinCommerce", "date": "2020-08-15", "total": 30900})
    pred = GOLD.model_copy(update={"merchant": "VinCommerce", "date": GOLD.date.replace(2020, 8, 15), "total": 30900})
    rep = aggregate([score_document("x", gold, pred, annotated={"merchant", "date", "total"})])
    assert rep["field_f1_micro"] == 1.0 and rep["total_exact_match"] == 1.0
    assert rep["per_field"]["items.name"]["f1"] is None and rep["per_field"]["payment_method"]["f1"] is None
