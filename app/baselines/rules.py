"""Baseline A: trích xuất hoá đơn từ văn bản OCR bằng luật / regex (không dùng model học máy).

Đầu vào là văn bản đã giữ bố cục cột (app.ocr.layout.to_text). Luật được viết và chỉnh CHỈ trên
tập dev. Mục đích: làm mốc so sánh — các tuần sau phải chứng minh hệ agent tốt hơn mốc này.
"""
from __future__ import annotations

import re

from app.normalize import normalize_text, parse_date, parse_qty, parse_vnd

# ---------------------------------------------------------------------------
# Token
# ---------------------------------------------------------------------------
# số tiền: 1.234.000 | 35,000 | 35 000 | 16,200.00 | 150000 ; không dính chữ số/dấu ở hai bên
MONEY = r"(?<![\d.,])-?\d{1,3}(?:[.,  ]\d{3})+(?:[.,]\d{2})?(?![\d])|(?<![\d.,])\d{4,9}(?![\d.,])"
MONEY_RE = re.compile(rf"({MONEY})\s*(?:đ|d|₫|vnđ|vnd|VND|VNĐ)?\b", re.IGNORECASE)
QTY = r"\d{1,3}(?:[.,]\d{1,3})?"

STRIP_ACCENT = lambda s: normalize_text(s, strip_accents=True)  # noqa: E731


def money_tokens(line: str) -> list[int]:
    out = []
    for m in MONEY_RE.finditer(line):
        raw = m.group(1).replace(" ", ".").replace(" ", ".")
        try:
            v = parse_vnd(raw)
        except ValueError:
            continue
        if v is not None:
            out.append(v)
    return out


def last_money(line: str) -> int | None:
    vals = money_tokens(line)
    return abs(vals[-1]) if vals else None


# ---------------------------------------------------------------------------
# Từ khoá (so khớp trên chuỗi đã bỏ dấu, chữ thường — chịu được lỗi dấu của OCR)
# ---------------------------------------------------------------------------
TOTAL_KW = ["tong cong", "tong thanh toan", "thanh toan", "khach phai tra", "phai thanh toan",
            "phai t.toan", "tong tien", "con lai", "final total", "total", "tien thanh toan", "tong so tien"]
NOT_TOTAL_KW = ["tong tien hang", "cong tien hang", "tong so luong", "tong so:", "tien khach", "khach dua",
                "khach tra", "tien thua", "tien thoi", "tra lai", "in usd", "usd", "hinh thuc", "tam tinh",
                "giam", "tong so mat hang", "tong sl", "phieu thanh toan", "phieu tam tinh"]
SUBTOTAL_KW = ["tong tien hang", "cong tien hang", "tam tinh", "thanh tien:", "tong so tien:", "cong:"]
DISCOUNT_KW = ["giam gia", "chiet khau", "khuyen mai", "voucher", "ma giam", "km ", "km:", "discount",
               "tong tien a giam", "tien giam"]
HEADER_STOP = ["hoa don", "phieu", "bill", "dia chi", "dc:", "d/c", "dt:", "tel", "hotline", "mst", "so hd",
               "ngay", "thu ngan", "ban:", "ma hd", "so:", "website", "www", "invoice", "receipt", "cashier",
               "printed", "customer", "check", "pax", "table"]
ITEM_STOP = TOTAL_KW + SUBTOTAL_KW + DISCOUNT_KW + ["so mat hang", "tong so", "tong sl", "so luong"]
ITEM_HEADER = ["ten hang", "mat hang", "ten mon", "don gia", "d.gia", "t.tien", "thanh tien", "sl", "items"]

PAYMENT_KW = [  # thứ tự quan trọng: ví điện tử trước "thanh toán"
    ("e_wallet", ["momo", "zalopay", "zalo pay", "vnpay", "shopeepay", "vi dien tu", "airpay"]),
    ("bank_transfer", ["chuyen khoan", "ck ngan hang", "ck:", "banking", "qr"]),
    ("card", ["the atm", "visa", "master", "quet the", "the ngan hang", "the tin dung", "pos", "card"]),
    ("cash", ["tien mat", "cash"]),
]
CATEGORY_KW = [
    ("food_and_drink", ["cafe", "coffee", "ca phe", "tra sua", "quan", "pho", "bun", "com ", "nha hang", "lau",
                        "restaurant", "bistro", "tea", "banh mi", "an uong", "kitchen", "bar"]),
    ("groceries", ["sieu thi", "mart", "minimart", "tien loi", "bach hoa", "tap hoa", "cua hang", "vincommerce",
                   "co.op", "coop", "cho ", "24h", "thuc pham"]),
    ("shopping", ["nha sach", "thoi trang", "dien may", "fashion", "shop", "store"]),
]


def has_kw(line: str, kws: list[str]) -> bool:
    s = STRIP_ACCENT(line) + " "
    return any(k in s for k in kws)


def has_letters(s: str) -> bool:
    return bool(re.search(r"[^\W\d_]{2,}", s))


# ---------------------------------------------------------------------------
# Trường đơn
# ---------------------------------------------------------------------------
def find_merchant(lines: list[str]) -> str | None:
    for ln in lines[:3]:   # tên cửa hàng luôn ở đầu; xa hơn dễ bắt nhầm "Beverage", tên nhóm món...
        t = ln.strip()
        if not has_letters(t) or has_kw(t, HEADER_STOP) or len(t) < 3:
            continue
        if sum(c.isdigit() for c in t) > len(t) * 0.3:   # dòng địa chỉ / số điện thoại
            continue
        if re.match(r"^\d+\s", t):                          # "321 Điện Biên Phủ ..." -> địa chỉ
            continue
        return re.sub(r"\s{2,}", " ", t)
    return None


def find_date(lines: list[str]):
    ranked = sorted(lines, key=lambda l: 0 if has_kw(l, ["ngay", "date", "gio"]) else 1)
    for ln in ranked:
        for m in re.finditer(r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}|ngày\s*\d{1,2}\s*tháng\s*\d{1,2}\s*năm\s*\d{4}",
                             ln, re.IGNORECASE):
            try:
                d = parse_date(m.group(0))
            except ValueError:
                continue
            if d and 2015 <= d.year <= 2030:
                return d
    return None


def value_on_or_after(lines: list[str], i: int) -> int | None:
    """Số tiền trên cùng dòng; nếu không có thì ở dòng ngay sau (OCR đôi khi tách cột)."""
    v = last_money(lines[i])
    if v is None and i + 1 < len(lines) and not has_letters(lines[i + 1]):
        v = last_money(lines[i + 1])
    return v


def find_total(lines: list[str]) -> tuple[int | None, int | None]:
    """Trả về (total, chỉ số dòng). Chọn dòng có từ khoá tổng CUỐI CÙNG (tổng cuối thường nằm dưới)."""
    best = (None, None)
    for i, ln in enumerate(lines):
        if has_kw(ln, TOTAL_KW) and not has_kw(ln, NOT_TOTAL_KW):
            v = value_on_or_after(lines, i)
            if v:
                best = (v, i)
    return best


def find_subtotal(lines: list[str], end: int | None) -> int | None:
    for i, ln in enumerate(lines[: end if end is not None else len(lines)]):
        if has_kw(ln, SUBTOTAL_KW):
            v = value_on_or_after(lines, i)
            if v:
                return v
    return None


def find_discount(lines: list[str]) -> int:
    for i, ln in enumerate(lines):
        if has_kw(ln, DISCOUNT_KW):
            v = value_on_or_after(lines, i)
            if v:
                return abs(v)
    return 0


def find_payment(text: str) -> str | None:
    lines = text.splitlines()
    # chỉ xét dòng có ngữ cảnh thanh toán: quét cả hoá đơn dễ bắt nhầm tên món ("vỉ" -> "vi", "QR"...)
    focus = [l for l in lines if has_kw(l, ["thanh toan", "hinh thuc", "pttt", "payment", "tien mat", "the ngan hang",
                                            "chuyen khoan", "momo", "zalopay", "vnpay", "visa"])]
    blob = STRIP_ACCENT("\n".join(focus)) + " "
    for code, kws in PAYMENT_KW:
        if any(k in blob for k in kws):
            return code
    return None


def find_category(merchant: str | None, text: str) -> str | None:
    for scope in (merchant or "", text):
        s = STRIP_ACCENT(scope) + " "
        for code, kws in CATEGORY_KW:
            if any(k in s for k in kws):
                return code
    return None


# ---------------------------------------------------------------------------
# Món hàng
# ---------------------------------------------------------------------------
UNIT_WORDS = r"(?:hop|hộp|goi|gói|chai|cai|cái|lon|kg|g|bo|bộ|ly|coc|cốc|dia|đĩa|phan|phần|tui|túi|cay|cây|cha|vỉ|vi|thung|thùng|lốc|loc|pcs|ea)"
# "2 x Cà phê sữa đá   58.000" — tên món phải bắt đầu bằng chữ (tránh nhầm "1x 24.000 đ  24.000 đ")
P_QTY_NAME = re.compile(rf"^\s*({QTY})\s*[xX×*]\s*([^\W\d_].*?)\s{{2,}}({MONEY})\s*\S*$")
# "2 x 35.000   70.000" | "2 x 45,000 = 90,000" | "x 115,000  115,000" (OCR mất SL)
# | "1x 170,000  55  170,000" (dấu "=" bị OCR đọc thành ký tự rác ngắn)
P_QTY_PRICE_TOTAL = re.compile(
    rf"^\s*({QTY})?\s*(?:{UNIT_WORDS}\s+)?[xX×*]?\s*({MONEY})\s*\S*\s+(?:\S{{1,3}}\s+)?=?\s*({MONEY})\s*\S*$",
    re.IGNORECASE)
P_QTY_UNIT_PRICE_TOTAL = re.compile(rf"^\s*({QTY})\s+{UNIT_WORDS}\s+({MONEY})\s+({MONEY})\s*\S*$", re.IGNORECASE)
P_QTY_PRICE = re.compile(rf"^\s*({QTY})?\s*[xX×*]\s*({MONEY})\s*\S*$")             # "2 x 45,000" (thiếu thành tiền)
P_COLUMNS = re.compile(rf"^\s*(.*?[^\W\d_].*?)\s{{2,}}({QTY})\s+({MONEY})\s+({MONEY})\s*\S*$")
P_NAME_TOTAL = re.compile(rf"^\s*([^\W\d_].*?)\s{{2,}}({MONEY})\s*\S*$")             # "Vn Coffee   90,000"


def _clean_name(s: str) -> str:
    s = re.sub(r"^\s*\d{8,14}\s+", "", s)            # mã vạch đầu dòng (siêu thị)
    s = re.sub(r"^\s*\d{1,2}[.)]\s+", "", s)          # "1. Tên món"
    return re.sub(r"\s{2,}", " ", s).strip(" .:-")


def _item(name: str, qty: str, unit_price: int | None, line_total: int) -> dict | None:
    try:
        q = parse_qty(qty.replace(" ", ""))
    except ValueError:
        return None
    if not name or not q or not line_total:
        return None
    return {"name": _clean_name(name), "qty": q, "unit_price": unit_price, "line_total": line_total}


def parse_items(lines: list[str], total_idx: int | None) -> list[dict]:
    # vùng món: từ sau dòng tiêu đề bảng / dòng ngày giờ tới trước khối tổng tiền
    end = total_idx if total_idx is not None else len(lines)
    for i, ln in enumerate(lines[:end]):
        if has_kw(ln, ITEM_STOP):
            end = i
            break
    start = 0
    for i, ln in enumerate(lines[:end]):
        if has_kw(ln, ITEM_HEADER) and not money_tokens(ln) or has_kw(ln, ["ngay", "thu ngan", "ban:", "so hd", "nv:"]):
            start = i + 1

    items, pending_name, pending_total = [], None, None
    for ln in lines[start:end]:
        if m := P_QTY_NAME.match(ln):                                  # 2 x Cà phê sữa đá   58.000
            it = _item(m.group(2), m.group(1), None, abs(parse_vnd(m.group(3))))
        elif m := P_COLUMNS.match(ln):                                 # Bạc xỉu   2   35.000   70.000
            it = _item(m.group(1), m.group(2), abs(parse_vnd(m.group(3))), abs(parse_vnd(m.group(4))))
        elif pending_name and (m := P_QTY_UNIT_PRICE_TOTAL.match(ln) or P_QTY_PRICE_TOTAL.match(ln)):
            # tên ở dòng trên, dòng này: "2 x 35.000   70.000" / "2 HOP 33,000 33,000" / "2 x 45,000 = 90,000"
            it = _item(pending_name, m.group(1) or "1", abs(parse_vnd(m.group(2))), abs(parse_vnd(m.group(3))))
        elif pending_name and pending_total and (m := P_QTY_PRICE.match(ln)):
            # ảnh nghiêng: thành tiền bị gom lên dòng tên ("Vn Coffee   90,000"), dòng này chỉ còn "2 x 45,000"
            it = _item(pending_name, m.group(1) or "1", abs(parse_vnd(m.group(2))), pending_total)
        elif m := P_NAME_TOTAL.match(ln):
            pending_name, pending_total = m.group(1).strip(), abs(parse_vnd(m.group(2)))
            continue
        else:
            if has_letters(ln) and not money_tokens(ln):
                pending_name, pending_total = ln.strip(), None
            continue
        if it:
            items.append(it)
        pending_name, pending_total = None, None
    return items


# ---------------------------------------------------------------------------
def extract(text: str) -> dict:
    lines = [l for l in text.splitlines() if l.strip()]
    total, total_idx = find_total(lines)
    merchant = find_merchant(lines)
    d = find_date(lines)
    discount = find_discount(lines)
    subtotal = find_subtotal(lines, total_idx)
    if subtotal is not None and total is not None and subtotal == total and discount:
        subtotal = None
    return {
        "merchant": merchant,
        "date": d.isoformat() if d else None,
        "items": parse_items(lines, total_idx),
        "subtotal": subtotal,
        "discount": discount,
        "total": total,
        "payment_method": find_payment(text),
        "category": find_category(merchant, text),
    }
