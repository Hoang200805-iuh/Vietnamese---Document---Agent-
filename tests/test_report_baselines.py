"""Phân loại lỗi trong scripts/report_baselines.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_baselines import classify_errors  # noqa: E402

from app.schemas import Receipt  # noqa: E402

GOLD = Receipt.model_validate({
    "merchant": "Cà phê Mây", "date": "2026-11-12",
    "items": [{"name": "Bạc xỉu", "qty": 2, "unit_price": 30000, "line_total": 60000},
              {"name": "Trà đào", "qty": 1, "unit_price": 45000, "line_total": 45000}],
    "subtotal": 105000, "discount": 10000, "total": 95000,
    "payment_method": "cash", "category": "food_and_drink",
})


def pred(**kw) -> Receipt:
    return GOLD.model_copy(deep=True, update=kw)


def test_perfect_prediction_has_no_errors():
    assert classify_errors(GOLD, GOLD.model_copy(deep=True), None) == []


def test_parse_failure():
    assert classify_errors(GOLD, None, None) == ["Output hỏng: không parse được JSON / sai schema"]


def test_total_categories():
    assert "total: lấy tổng trước giảm giá (quên trừ giảm giá)" in classify_errors(GOLD, pred(total=105000), None)
    assert "total: đọc nhầm 1–2 chữ số" in classify_errors(GOLD, pred(total=96000), None)
    assert "total: sai bậc (thừa/thiếu chữ số 0, '45' thay vì 45000)" in classify_errors(GOLD, pred(total=950000), None)
    assert "total: bỏ trống" in classify_errors(GOLD, pred(total=None), None)
    assert any(e.startswith("total: lấy nhầm") for e in classify_errors(GOLD, pred(total=200000), None))


def test_date_swap_and_items():
    from datetime import date
    errs = classify_errors(GOLD, pred(date=date(2026, 12, 11), items=GOLD.items[:1]), None)
    assert "date: đảo ngày/tháng" in errs
    assert "items: bỏ sót dòng món" in errs


def test_partial_labels_only_score_annotated_fields():
    errs = classify_errors(GOLD, pred(items=[], payment_method=None, category=None), {"merchant", "date", "total"})
    assert errs == []
