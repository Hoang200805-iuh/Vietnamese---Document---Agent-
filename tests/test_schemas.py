import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.schemas import Receipt

SAMPLES = sorted((Path(__file__).parents[1] / "data" / "samples" / "synth" / "labels").glob("*.json"))


def make(**over):
    base = {
        "merchant": "Cà Phê Gió Chiều", "date": "12/11/2026",
        "items": [{"name": "Bạc xỉu", "qty": 2, "unit_price": "35.000", "line_total": "70.000"},
                  {"name": "Bánh mì", "qty": 1, "unit_price": 20000, "line_total": 20000}],
        "subtotal": 90000, "discount": "-10.000đ", "total": "80.000đ",
        "payment_method": "cash", "category": "food_and_drink",
    }
    base.update(over)
    return Receipt.model_validate(base)


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_sample_labels_valid_and_consistent(path):
    r = Receipt.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert r.consistency_errors() == []


def test_normalizes_messy_values():
    r = make()
    assert r.discount == 10000 and r.total == 80000 and str(r.date) == "2026-11-12"
    assert r.is_consistent


def test_detects_wrong_total():
    errs = make(total=90000).consistency_errors()
    assert len(errs) == 1 and "total" in errs[0]


def test_detects_wrong_line_and_subtotal():
    r = make(items=[{"name": "Bạc xỉu", "qty": 2, "unit_price": 35000, "line_total": 60000}], subtotal=90000)
    errs = r.consistency_errors()
    assert any("Dòng 1" in e for e in errs) and any("subtotal" in e for e in errs)


def test_weighed_item_rounding_tolerated():
    r = make(items=[{"name": "Thịt heo", "qty": "0,452", "unit_price": 179900, "line_total": 81300}],
             subtotal=81300, discount=0, total=81300)
    assert r.is_consistent


def test_missing_total_is_flagged():
    assert "Thiếu tổng" in make(total=None).consistency_errors()[0]


@pytest.mark.parametrize("field, value", [("payment_method", "bitcoin"), ("category", "xyz"), ("unknown_field", 1)])
def test_rejects_invalid(field, value):
    with pytest.raises(ValidationError):
        make(**{field: value})


def test_total_rounded_to_100_or_1000_is_consistent():
    from app.schemas import Receipt, is_rounded
    assert is_rounded(420750, 421000) and is_rounded(196081, 196100) and is_rounded(1429700, 1430000)
    assert not is_rounded(125220, 126000) and not is_rounded(18900, 19900) and not is_rounded(500, 500)
    assert is_rounded(124500, 125000) and is_rounded(124500, 124000)
    r = Receipt(items=[{"name": "a", "line_total": 420750}], total=421000)
    assert r.consistency_errors() == []
    assert Receipt(items=[{"name": "a", "line_total": 125220}], total=126000).consistency_errors()
