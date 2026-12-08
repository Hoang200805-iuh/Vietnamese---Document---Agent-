"""Phân loại danh mục chi tiêu cho node `classify` của Extractor.

Thứ tự: (1) danh mục model trả về nếu hợp lệ; (2) luật từ khoá trên tên cửa hàng + tên món;
(3) 'other'. Luật từ khoá là đường dự phòng rẻ, chạy được cả khi model bỏ trống.
"""
from __future__ import annotations

import re
import unicodedata

from app.schemas import Category

# so khớp trên chuỗi đã bỏ dấu, viết thường -> chịu được lỗi dấu của OCR
KEYWORDS: dict[str, list[str]] = {
    Category.food_and_drink.value: [
        "ca phe", "cafe", "coffee", "tra sua", "milk tea", "quan", "nha hang", "restaurant", "pho", "bun",
        "com ", "banh mi", "lau", "nuong", "bbq", "pizza", "kfc", "lotteria", "jollibee", "highlands",
        "starbucks", "phuc long", "trung nguyen", "an vat", "bakery", "kem", "che ", "sinh to", "nuoc ep",
    ],
    Category.groceries.value: [
        "sieu thi", "mart", "tap hoa", "bach hoa", "circle k", "family mart", "familymart", "gs25",
        "ministop", "co.op", "coop", "winmart", "vinmart", "big c", "go!", "aeon", "lotte", "emart",
        "bach hoa xanh", "cua hang tien loi", "rau", "thit", "trung ga", "sua tuoi",
    ],
    Category.shopping.value: [
        "thoi trang", "fashion", "dien may", "gia dung", "dien thoai", "noi that", "my pham", "nha sach",
        "giay", "quan ao", "ao thun", "the gioi di dong", "dien may xanh", "uniqlo", "shop",
    ],
}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def keyword_category(merchant: str | None, item_names: list[str]) -> str | None:
    """Danh mục khớp nhiều từ khoá nhất; tên cửa hàng nặng gấp 3 tên món. None nếu không khớp gì."""
    m, items = f" {fold(merchant or '')} ", " ".join(fold(n) for n in item_names)
    best, best_score = None, 0
    for cat, kws in KEYWORDS.items():
        score = sum(3 * (kw in m) + (kw in items) for kw in kws)
        if score > best_score:
            best, best_score = cat, score
    return best


def classify(receipt: dict) -> tuple[str, str]:
    """-> (danh mục, nguồn: 'model' | 'keywords' | 'default')."""
    valid = {c.value for c in Category}
    if receipt.get("category") in valid:
        return receipt["category"], "model"
    cat = keyword_category(receipt.get("merchant"), [it.get("name", "") for it in receipt.get("items") or []])
    return (cat, "keywords") if cat else (Category.other.value, "default")
