"""Sinh nội dung hoá đơn (nhãn chuẩn + thông tin trình bày) — chưa render ảnh.

Bất biến luôn đúng:  subtotal = Σ line_total ;  total = subtotal − discount
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from . import catalog as C

DATE_START = date(2026, 8, 1)
DATE_END = date(2026, 11, 30)

FONTS = [  # (file thường, file đậm hoặc None, hệ số cỡ chữ, trọng số chọn)
    ("IBMPlexMono-Regular.ttf", "IBMPlexMono-Bold.ttf", 1.0, 3),
    ("RobotoMono.ttf", None, 1.0, 3),
    ("NotoSansMono.ttf", None, 1.0, 2),
    ("SpaceMono-Regular.ttf", "SpaceMono-Bold.ttf", 0.95, 2),
    ("VT323-Regular.ttf", None, 1.35, 1),
    ("BeVietnamPro-Regular.ttf", "BeVietnamPro-Bold.ttf", 1.0, 2),
]


@dataclass
class Receipt:
    id: str
    label: dict                      # đúng schema trích xuất (nhãn vàng)
    merchant: C.Merchant
    printed: dict = field(default_factory=dict)  # mọi thứ chỉ để in (giờ, số HĐ, tiền khách đưa...)


# ---------------------------------------------------------------------------
def round_to(v: float, step: int) -> int:
    return int(round(v / step) * step)


def sample_price(rng: random.Random, lo_k: float, hi_k: float, store_type: str) -> int:
    v = rng.uniform(lo_k, hi_k) * 1000
    if store_type in ("supermarket", "convenience") and v >= 5000 and rng.random() < 0.5:
        return round_to(v, 1000) - 100  # kiểu giá siêu thị 32.900
    return max(500, round_to(v, 1000 if v >= 5000 else 500))


def build_merchants(rng: random.Random) -> list[C.Merchant]:
    merchants = []
    for store_type, names in C.MERCHANT_NAMES.items():
        category = C.STORE_TYPES[store_type][0]
        for name in names:
            dist, city = rng.choice(C.DISTRICTS)
            address = f"{rng.randint(1, 350)} {rng.choice(C.STREETS)}, {dist}, {city}"
            phone = f"0{rng.choice([28, 24, 90, 91, 93, 97, 98, 35, 70])}{rng.randint(1000000, 9999999)}"
            font = rng.choices(FONTS, weights=[f[3] for f in FONTS])[0]
            sep = rng.choice([".", ".", ","])
            style = {
                "font": font[0], "font_bold": font[1], "font_scale": font[2],
                "paper_width": rng.choice([480, 520, 576, 640]),
                "font_size": rng.randint(19, 24),
                "money_sep": sep,
                "money_suffix": rng.choice(["", "", "đ", " đ", " VND", "₫"]),
                "qty_dec_sep": "," if sep == "." else ".",
                "item_layout": rng.choice(
                    ["columns", "two_line", "qty_name"] if store_type in ("cafe", "restaurant")
                    else ["columns", "two_line", "two_line"]
                ),
                "date_format": rng.choice(DATE_FORMATS),
                "upper_name": rng.random() < 0.6,
                "title": rng.choice(C.TITLES[store_type]),
                "separator": rng.choice(["-", "=", "line", "*", "."]),
                "show_subtotal": rng.random() < 0.7,
                "ink": rng.choice(["black", "black", "thermal"]),
            }
            merchants.append(C.Merchant(name, store_type, category, address, phone, style))
    return merchants


DATE_FORMATS = [
    "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d/%m/%y %H:%M",
    "%Y-%m-%d %H:%M:%S", "NGAY_GIO", "VERBOSE",
]

HOURS = {
    "cafe": list(range(7, 23)),
    "restaurant": [10, 11, 12, 13, 17, 18, 19, 20, 21],
    "supermarket": list(range(8, 22)),
    "convenience": list(range(0, 24)),
}


def format_date(dt: datetime, fmt: str) -> str:
    if fmt == "NGAY_GIO":
        return f"Ngày: {dt:%d/%m/%Y}   Giờ: {dt:%H:%M}"
    if fmt == "VERBOSE":
        return f"Ngày {dt.day:02d} tháng {dt.month:02d} năm {dt.year} - {dt:%H:%M}"
    return dt.strftime(fmt)


def sample_receipt(rng: random.Random, rid: str, merchants: list[C.Merchant],
                   merchant_weights: list[float]) -> Receipt:
    m = rng.choices(merchants, weights=merchant_weights)[0]
    category, catalog_items, (n_lo, n_hi) = C.STORE_TYPES[m.store_type]

    # ---- thời gian
    day = DATE_START + timedelta(days=rng.randint(0, (DATE_END - DATE_START).days))
    dt = datetime(day.year, day.month, day.day, rng.choice(HOURS[m.store_type]),
                  rng.randint(0, 59), rng.randint(0, 59))

    # ---- món hàng
    n_items = rng.randint(n_lo, n_hi)
    chosen = rng.sample(catalog_items, k=min(n_items, len(catalog_items)))
    pax = rng.randint(1, 6)  # số khách (quán ăn)
    items = []
    for name, lo, hi, by_weight in chosen:
        unit_price = sample_price(rng, lo, hi, m.store_type)
        if by_weight:
            qty = round(rng.uniform(0.2, 1.8), 3)
            line_total = round_to(qty * unit_price, 100)
        else:
            if name in ("Trà đá", "Khăn lạnh") or (name == "Cơm trắng" and rng.random() < 0.5):
                qty = pax
            elif m.store_type == "supermarket":
                qty = rng.choices([1, 2, 3, 4, 6], weights=[60, 20, 8, 7, 5])[0]
            else:
                qty = rng.choices([1, 2, 3, 4], weights=[60, 25, 10, 5])[0]
            line_total = qty * unit_price
        items.append({"name": name, "qty": qty, "unit_price": unit_price, "line_total": line_total})

    subtotal = sum(i["line_total"] for i in items)

    # ---- giảm giá
    discount, discount_text = 0, None
    if rng.random() < 0.28:
        if rng.random() < 0.5:
            pct = rng.choice([5, 10, 15, 20])
            discount = round_to(subtotal * pct / 100, 1000)
            discount_text = rng.choice([f"Chiết khấu ({pct}%)", f"Giảm giá {pct}%", f"KM {pct}%"])
        else:
            discount = rng.choice([5000, 10000, 15000, 20000, 30000, 50000])
            discount_text = rng.choice(["Giảm giá", "Voucher", "Khuyến mãi", "Mã giảm giá"])
        if discount >= subtotal:
            discount, discount_text = 0, None
    total = subtotal - discount

    # ---- thanh toán
    method = rng.choices(list(C.PAYMENT_WEIGHTS), weights=list(C.PAYMENT_WEIGHTS.values()))[0]
    show_payment = rng.random() < 0.8
    printed = {
        "datetime": dt,
        "date_text": format_date(dt, m.style["date_format"]),
        "invoice_no": rng.choice(["HĐ", "Số HĐ", "Số", "Mã HĐ", "No"]) + ": "
                      + rng.choice([f"{rng.randint(1, 99999):06d}", f"HD{rng.randint(10**7, 10**8 - 1)}",
                                    f"{dt:%y%m%d}-{rng.randint(1, 999):03d}"]),
        "cashier": rng.choice(["Thu ngân", "NV", "Nhân viên", "Thu ngân"]) + ": "
                   + rng.choice(["Lan", "Hùng", "Thảo", "Minh", "Ngọc", "Tuấn", "Vy", "Quốc"]),
        "table": (f"Bàn: {rng.randint(1, 30)}" if m.store_type in ("cafe", "restaurant") and rng.random() < 0.7
                  else None),
        "pax": pax if m.store_type == "restaurant" and rng.random() < 0.4 else None,
        "discount_text": discount_text,
        "payment_text": rng.choice(C.PAYMENT_METHODS[method]) if show_payment else None,
        "footer": rng.sample(C.FOOTERS, k=rng.randint(1, 2)),
        "wifi": f"Wifi: {rng.choice(['khongcopass', '12345678', 'motden10', 'cafengon'])}"
                if m.store_type == "cafe" and rng.random() < 0.5 else None,
    }
    if show_payment and method == "cash" and rng.random() < 0.7:
        given = total
        for note in (10000, 20000, 50000, 100000, 200000, 500000):
            if note >= total:
                given = note if rng.random() < 0.6 else round_to(total + note, note)
                break
        else:
            given = round_to(total + 250000, 500000)
        if given < total:
            given = total
        printed["cash_given"], printed["change"] = given, given - total

    label = {
        "merchant": m.name,
        "date": dt.date().isoformat(),
        "items": items,
        "subtotal": subtotal,
        "discount": discount,
        "total": total,
        "payment_method": method if show_payment else None,
        "category": category,
    }
    # Nhãn chỉ chứa thông tin THỰC SỰ in trên hoá đơn (quy ước gán nhãn trong data/README.md)
    if not (m.style["show_subtotal"] or discount):
        label["subtotal"] = None          # không in dòng "Tổng tiền hàng"
    if m.style["item_layout"] == "qty_name":
        for it in items:
            it["unit_price"] = None       # bố cục "2 x Tên món ..... 58.000" không in đơn giá
    return Receipt(id=rid, label=label, merchant=m, printed=printed)
