"""Render nội dung hoá đơn thành ảnh "sạch" (như bản in, chưa chụp)."""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .receipt import Receipt

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"


@lru_cache(maxsize=64)
def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / name), size)


def fmt_money(v: int, style: dict) -> str:
    s = f"{v:,}".replace(",", style["money_sep"])
    return s + style["money_suffix"]


def fmt_qty(q: float | int, style: dict) -> str:
    if isinstance(q, int) or float(q).is_integer():
        return str(int(q))
    return f"{q:.3f}".replace(".", style["qty_dec_sep"])


class Printer:
    """Máy in dòng đơn giản: con trỏ y chạy dọc, hỗ trợ căn giữa / trái-phải / cột."""

    def __init__(self, style: dict, rng: random.Random):
        self.s, self.rng = style, rng
        self.W = style["paper_width"]
        self.margin = int(self.W * 0.05)
        self.size = int(style["font_size"] * style["font_scale"])
        self.font = load_font(style["font"], self.size)
        self.bold_font = load_font(style["font_bold"] or style["font"], self.size)
        self.fake_bold = style["font_bold"] is None
        self.line_h = int(self.size * rng.uniform(1.25, 1.45))
        self.img = Image.new("L", (self.W, 6000), 255)
        self.d = ImageDraw.Draw(self.img)
        self.y = int(self.size * 1.5)
        ink = style["ink"]
        self.ink = rng.randint(0, 40) if ink == "black" else rng.randint(40, 95)

    # -- tiện ích
    def _font(self, bold: bool, scale: float = 1.0) -> ImageFont.FreeTypeFont:
        if scale == 1.0:
            return self.bold_font if bold else self.font
        return load_font((self.s["font_bold"] or self.s["font"]) if bold else self.s["font"],
                         int(self.size * scale))

    def width(self, text: str, bold=False, scale=1.0) -> float:
        return self._font(bold, scale).getlength(text)

    def _draw(self, x: float, text: str, bold=False, scale=1.0):
        stroke = 1 if (bold and self.fake_bold) else 0
        self.d.text((x, self.y), text, font=self._font(bold, scale), fill=self.ink,
                    stroke_width=stroke, stroke_fill=self.ink)

    def newline(self, k: float = 1.0):
        self.y += int(self.line_h * k)

    def wrap(self, text: str, max_w: float, bold=False, scale=1.0) -> list[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if self.width(cand, bold, scale) <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        return lines + ([cur] if cur else [])

    # -- thao tác in
    def center(self, text: str, bold=False, scale=1.0):
        usable = self.W - 2 * self.margin
        while scale > 0.7 and self.width(text, bold, scale) > usable and len(text.split()) == 1:
            scale -= 0.05
        for line in self.wrap(text, usable, bold, scale):
            self._draw((self.W - self.width(line, bold, scale)) / 2, line, bold, scale)
            self.newline(scale)

    def left(self, text: str, bold=False, indent=0):
        for line in self.wrap(text, self.W - 2 * self.margin - indent, bold):
            self._draw(self.margin + indent, line, bold)
            self.newline()

    def lr(self, left: str, right: str, bold=False, scale=1.0):
        self._draw(self.margin, left, bold, scale)
        self._draw(self.W - self.margin - self.width(right, bold, scale), right, bold, scale)
        self.newline(scale)

    def sep(self):
        kind = self.s["separator"]
        y = self.y + self.line_h // 2 - 2
        if kind == "line":
            self.d.line([(self.margin, y), (self.W - self.margin, y)], fill=self.ink, width=2)
        else:
            n = int((self.W - 2 * self.margin) / max(self.width(kind), 1))
            self._draw(self.margin, kind * n)
        self.newline()

    def columns(self, cells: list[str], xs: list[float], aligns: list[str], bold=False):
        for text, x, a in zip(cells, xs, aligns):
            if a == "r":
                x = x - self.width(text, bold)
            self._draw(x, text, bold)

    def finish(self) -> Image.Image:
        return self.img.crop((0, 0, self.W, self.y + self.line_h * 2))


def render_receipt(r: Receipt, rng: random.Random) -> Image.Image:
    s, lab, p, m = r.merchant.style, r.label, r.printed, r.merchant
    pr = Printer(s, rng)
    money = lambda v: fmt_money(v, s)  # noqa: E731

    # ---- đầu hoá đơn
    pr.center(m.name.upper() if s["upper_name"] else m.name, bold=True, scale=rng.uniform(1.2, 1.5))
    pr.center(m.address, scale=0.85)
    pr.center(f"ĐT: {m.phone[:4]}.{m.phone[4:7]}.{m.phone[7:]}", scale=0.85)
    pr.newline(0.5)
    pr.center(s["title"], bold=True, scale=1.15)
    pr.newline(0.3)
    pr.left(p["invoice_no"])
    pr.left(p["date_text"])
    extra = [x for x in (p["table"], p["cashier"]) if x]
    if p["pax"]:
        extra.append(f"Số khách: {p['pax']}")
    if extra:
        pr.left("   ".join(extra))
    pr.sep()

    # ---- bảng món
    W, mg = pr.W, pr.margin
    right = W - mg
    layout = s["item_layout"]
    if layout == "columns":
        x_total = right
        x_price = right - pr.width("0" * 9)
        x_qty = x_price - pr.width("0" * 9)
        name_w = x_qty - pr.width("0" * 4) - mg
        pr.columns(["Tên hàng", "SL", "Đ.Giá", "T.Tiền"], [mg, x_qty, x_price, x_total],
                   ["l", "r", "r", "r"], bold=True)
        pr.newline()
        pr.sep()
        for it in lab["items"]:
            lines = pr.wrap(it["name"], name_w)
            bare = {**s, "money_suffix": ""}  # trong bảng cột không in đơn vị tiền
            pr.columns([lines[0], fmt_qty(it["qty"], s), fmt_money(it["unit_price"], bare),
                        fmt_money(it["line_total"], bare)],
                       [mg, x_qty, x_price, x_total], ["l", "r", "r", "r"])
            pr.newline()
            for extra_line in lines[1:]:
                pr._draw(mg, extra_line)
                pr.newline()
    elif layout == "two_line":
        numbered = rng.random() < 0.3
        for i, it in enumerate(lab["items"], 1):
            pr.left((f"{i}. " if numbered else "") + it["name"])
            pr.lr(f"   {fmt_qty(it['qty'], s)} x {money(it['unit_price'])}", money(it["line_total"]))
    else:  # qty_name: "2 x Cà phê sữa đá ........ 58.000"
        for it in lab["items"]:
            text = f"{fmt_qty(it['qty'], s)} x {it['name']}"
            total_txt = money(it["line_total"])
            avail = W - 2 * mg - pr.width(total_txt) - pr.width("  ")
            lines = pr.wrap(text, avail)
            pr.lr(lines[0], total_txt)
            for extra_line in lines[1:]:
                pr.left(extra_line, indent=int(pr.width("2 x ")))
    pr.sep()

    # ---- tổng
    if rng.random() < 0.3:
        pr.lr("Số mặt hàng:", str(len(lab["items"])))
    if s["show_subtotal"] or lab["discount"]:
        pr.lr(rng.choice(["Tổng tiền hàng:", "Cộng tiền hàng:", "Thành tiền:", "Tạm tính:"]), money(lab["subtotal"]))
    if lab["discount"]:
        pr.lr(p["discount_text"] + ":", "-" + money(lab["discount"]))
    pr.lr(rng.choice(["TỔNG CỘNG:", "Tổng thanh toán:", "THANH TOÁN:", "TỔNG TIỀN:", "Khách phải trả:"]),
          money(lab["total"]), bold=True, scale=rng.choice([1.0, 1.15, 1.25]))
    if p["payment_text"]:
        pr.lr(rng.choice(["Hình thức TT:", "Thanh toán:", "PTTT:"]), p["payment_text"])
    if "cash_given" in p:
        pr.lr(rng.choice(["Tiền khách đưa:", "Khách đưa:", "Tiền nhận:"]), money(p["cash_given"]))
        pr.lr(rng.choice(["Tiền thối lại:", "Tiền trả lại:", "Tiền thừa:"]), money(p["change"]))
    pr.sep()

    # ---- cuối
    if p["wifi"]:
        pr.center(p["wifi"], scale=0.9)
    for f in p["footer"]:
        pr.center(f, scale=0.9)
    return pr.finish()
