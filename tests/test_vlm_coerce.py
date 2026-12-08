"""coerce_receipt: chỉ đổi tên khoá / bỏ khoá lạ / bỏ giá trị sai kiểu — không bao giờ tự tính giá trị."""
from app.baselines.vlm import coerce_receipt


def test_valid_output_untouched():
    d = {"merchant": "A", "total": 1000, "items": [{"name": "x", "line_total": 1000}]}
    out, ok = coerce_receipt(d)
    assert ok and out is d


def test_item_aliases_and_extra_keys():
    d = {"date": "2020-08-14", "bank_transfer": None, "e_wallet": None, "payment_method": "cash",
         "items": [{"name": "VPI Loại 6K", "quantity": 2, "price": 6000, "total": 12000, "discount": 0}]}
    out, ok = coerce_receipt(d)
    assert not ok
    assert out["items"] == [{"name": "VPI Loại 6K", "qty": 2.0, "unit_price": 6000, "line_total": 12000}]
    assert out["payment_method"] == "cash" and "bank_transfer" not in out


def test_canonical_key_wins_over_alias():
    out, _ = coerce_receipt({"total": 5000, "total_amount": 9000, "extra": 1})
    assert out["total"] == 5000


def test_bad_enum_and_item_without_total_dropped_not_invented():
    d = {"payment_method": "PTTTT", "total": 68000,
         "items": [{"name": "Cà phê", "qty": 1, "unit_price": 38000}, {"name": "Trà", "line_total": 30000}]}
    out, ok = coerce_receipt(d)
    assert not ok
    assert out["payment_method"] is None
    assert out["items"] == [{"name": "Trà", "qty": 1.0, "unit_price": None, "line_total": 30000}]  # không tự tính 38000
    assert out["total"] == 68000


def test_parse_error_passthrough():
    out, ok = coerce_receipt({"_parse_error": "abc"})
    assert not ok and "_parse_error" in out
