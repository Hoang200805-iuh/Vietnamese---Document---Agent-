"""Chuẩn hoá giá trị đọc từ hoá đơn: tiền VND, số lượng, ngày, chuỗi tiếng Việt.

Dùng chung cho: schema (parse output của model) và eval (so sánh với nhãn).
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime

# ---------------------------------------------------------------------------
# Tiền VND
# ---------------------------------------------------------------------------
_CURRENCY = re.compile(r"(vnđ|vnd|đồng|dong|đ|₫|d\b)", re.IGNORECASE)


def parse_vnd(value) -> int | None:
    """'150.000đ' | '150,000 VND' | '1.234.100' | '150k' | 150000.0 -> 150000.

    Tiền Việt không có phần lẻ, nên dấu '.' và ',' luôn được hiểu là ngăn cách hàng nghìn,
    trừ trường hợp '45.18' (USD) — có 1-2 chữ số sau dấu thì coi là số thập phân.
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("bool không phải số tiền")
    if isinstance(value, (int, float)):
        return int(round(value))
    s = unicodedata.normalize("NFC", str(value)).strip().lower()
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = _CURRENCY.sub("", s).replace(" ", "").strip("()-+:")
    mult = 1
    if s.endswith("k"):
        mult, s = 1000, s[:-1]
    if not s:
        return None
    m = re.fullmatch(r"(\d{1,3}(?:([.,])\d{3})+)[.,](\d{1,2})", s)
    if m and s[m.end(1)] != m.group(2):  # '16,200.00' / '16.200,00': có phần lẻ sau dấu nghìn
        s = m.group(1)
    if re.fullmatch(r"\d+([.,]\d{1,2})", s):  # số thập phân thật: 45.18 / 1,5k
        v = float(s.replace(",", "."))
    elif re.fullmatch(r"\d{1,3}([.,]\d{3})+|\d+", s):
        v = float(re.sub(r"[.,]", "", s))
    else:
        raise ValueError(f"không đọc được số tiền: {value!r}")
    v = int(round(v * mult))
    return -v if neg else v


def parse_qty(value) -> float | None:
    """'2' -> 2 ; '0,452' -> 0.452 ; '1.228' (kg) -> 1.228. Số lượng có thể lẻ (hàng cân)."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("bool không phải số lượng")
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        s = str(value).strip().lower().replace(" ", "").removesuffix("kg")
        v = float(s.replace(",", "."))
    return int(v) if v.is_integer() else round(v, 3)


# ---------------------------------------------------------------------------
# Ngày
# ---------------------------------------------------------------------------
_DATE_PATTERNS = [
    (re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"), ("y", "m", "d")),
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})"), ("d", "m", "y")),
    (re.compile(r"ngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})"), ("d", "m", "y")),
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})\b"), ("d", "m", "yy")),
]


def parse_date(value) -> date | None:
    """Chấp nhận ISO, dd/mm/yyyy, dd-mm-yy, 'Ngày 12 tháng 11 năm 2026'. Luôn hiểu ngày trước tháng."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = unicodedata.normalize("NFC", str(value)).strip().lower()
    for pat, order in _DATE_PATTERNS:
        m = pat.search(s)
        if m:
            parts = dict(zip(order, (int(g) for g in m.groups())))
            year = parts.get("y") or 2000 + parts["yy"]
            return date(year, parts["m"], parts["d"])
    raise ValueError(f"không đọc được ngày: {value!r}")


# ---------------------------------------------------------------------------
# Chuỗi
# ---------------------------------------------------------------------------
def normalize_text(s: str | None, strip_accents: bool = False) -> str:
    """NFC (gộp dấu dựng sẵn/tổ hợp), chữ thường, gộp khoảng trắng, bỏ dấu câu thừa ở hai đầu."""
    if not s:
        return ""
    s = unicodedata.normalize("NFC", str(s)).casefold()
    if strip_accents:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
        s = s.replace("đ", "d")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;-_*")
