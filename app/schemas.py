"""Schema trích xuất hoá đơn (Pydantic v2).

Hai tầng kiểm tra:
  1. Validate (raise ValidationError): đúng kiểu, đúng định dạng — tự chuẩn hoá '150.000đ', '12/11/2026'...
  2. consistency_errors() (không raise): logic số học trên hoá đơn — dùng cho bước self-check/retry
     của Extractor (tuần 3), vì model có thể đọc sai số nhưng vẫn đúng kiểu.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.normalize import parse_date, parse_qty, parse_vnd


def is_rounded(exact: int, total: int) -> bool:
    """Siêu thị/cửa hàng VN hay làm tròn số tiền phải trả tới 100đ hoặc 1.000đ (420.750 -> 421.000)."""
    d = abs(total - exact)
    return 0 < d and ((total % 100 == 0 and d <= 50) or (total % 1000 == 0 and d <= 500))


class Category(str, Enum):
    food_and_drink = "food_and_drink"   # quán ăn, cà phê
    groceries = "groceries"             # siêu thị, tạp hoá, cửa hàng tiện lợi
    shopping = "shopping"               # quần áo, đồ gia dụng, điện máy
    other = "other"


class PaymentMethod(str, Enum):
    cash = "cash"
    card = "card"
    bank_transfer = "bank_transfer"
    e_wallet = "e_wallet"


NonNegInt = Annotated[int, Field(ge=0)]
VND = Annotated[NonNegInt, BeforeValidator(parse_vnd), Field(description="Số tiền VND, số nguyên")]
# ràng buộc ge=0 đặt bên trong để không áp lên None
OptVND = Annotated[NonNegInt | None, BeforeValidator(parse_vnd), Field(default=None)]
Qty = Annotated[float, BeforeValidator(parse_qty), Field(gt=0, description="Số lượng, có thể lẻ (kg)")]
OptDate = Annotated[date | None, BeforeValidator(parse_date), Field(default=None)]


def _discount(v) -> int:
    """Hoá đơn hay in giảm giá dạng '-10.000' -> luôn lưu số dương; thiếu thì 0."""
    parsed = parse_vnd(v)
    return abs(parsed) if parsed is not None else 0


Discount = Annotated[int, BeforeValidator(_discount), Field(ge=0)]


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Tên món/hàng như in trên hoá đơn")
    qty: Qty = 1
    unit_price: OptVND = None
    line_total: VND


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, use_enum_values=True)

    merchant: str | None = Field(default=None, description="Tên cửa hàng (dòng tiêu đề)")
    date: OptDate = None
    items: list[LineItem] = Field(default_factory=list)
    subtotal: OptVND = None
    discount: Discount = 0
    total: OptVND = None
    payment_method: PaymentMethod | None = None
    category: Category | None = None

    # ------------------------------------------------------------------
    def consistency_errors(self, tol: int = 0) -> list[str]:
        """Danh sách lỗi logic (rỗng = hợp lệ). Thông báo bằng tiếng Việt để đưa thẳng vào prompt sửa lỗi."""
        errs: list[str] = []
        for i, it in enumerate(self.items, 1):
            if it.unit_price is not None:
                expect = it.qty * it.unit_price
                # hàng cân thường làm tròn tới 100đ (hoặc 1000đ)
                slack = max(tol, 1000 if not float(it.qty).is_integer() else 0)
                if abs(expect - it.line_total) > slack:
                    errs.append(f"Dòng {i} '{it.name}': {it.qty} x {it.unit_price} = {expect:.0f}"
                                f" nhưng thành tiền là {it.line_total}.")
        items_sum = sum(it.line_total for it in self.items)
        if self.subtotal is not None and self.items and abs(items_sum - self.subtotal) > tol:
            errs.append(f"Tổng các dòng = {items_sum} khác tổng tiền hàng (subtotal) = {self.subtotal}.")
        if self.total is None:
            errs.append("Thiếu tổng thanh toán (total).")
        else:
            base = self.subtotal if self.subtotal is not None else (items_sum if self.items else None)
            if base is not None and abs(base - self.discount - self.total) > tol                     and not is_rounded(base - self.discount, self.total):
                errs.append(f"Tổng tiền hàng {base} − giảm giá {self.discount} = {base - self.discount}"
                            f" nhưng total = {self.total}.")
        if self.discount and self.subtotal is not None and self.discount > self.subtotal:
            errs.append(f"Giảm giá {self.discount} lớn hơn tổng tiền hàng {self.subtotal}.")
        return errs

    @property
    def is_consistent(self) -> bool:
        return not self.consistency_errors()
