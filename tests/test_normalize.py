from datetime import date

import pytest

from app.normalize import normalize_text, parse_date, parse_qty, parse_vnd


@pytest.mark.parametrize("raw, expected", [
    ("150.000đ", 150000), ("150,000 VND", 150000), ("150000", 150000), ("150.000 ₫", 150000),
    ("1.234.100", 1234100), ("150k", 150000), ("1,5k", 1500), ("-10.000", -10000),
    (150000.0, 150000), ("45.18", 45), (None, None), ("", None),
    ("16,200.00", 16200), ("16.200,00", 16200), ("1,234,500.00 VND", 1234500),
])
def test_parse_vnd(raw, expected):
    assert parse_vnd(raw) == expected


def test_parse_vnd_rejects_garbage():
    with pytest.raises(ValueError):
        parse_vnd("mười nghìn")


@pytest.mark.parametrize("raw, expected", [("2", 2), ("0,452", 0.452), ("1.228", 1.228), (3.0, 3), ("0.5kg", 0.5)])
def test_parse_qty(raw, expected):
    assert parse_qty(raw) == expected


@pytest.mark.parametrize("raw", [
    "12/11/2026", "12-11-2026 14:32", "2026-11-12 14:32:05", "12/11/26 08:00",
    "Ngày 12 tháng 11 năm 2026 - 14:32", "Ngày: 12/11/2026   Giờ: 14:32",
])
def test_parse_date_formats(raw):
    assert parse_date(raw) == date(2026, 11, 12)


def test_normalize_text_unicode_forms():
    # cùng chữ "Phở" nhưng một bản dùng dấu tổ hợp (NFD) — phải bằng nhau sau chuẩn hoá
    import unicodedata
    nfd = unicodedata.normalize("NFD", "Phở Bò")
    assert nfd != "Phở Bò"
    assert normalize_text(nfd) == normalize_text("  PHỞ   BÒ ") == "phở bò"
    assert normalize_text("Đường Cát", strip_accents=True) == "duong cat"
