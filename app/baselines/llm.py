"""Baseline C: văn bản OCR -> Gemini -> JSON theo schema Receipt.

    from app.baselines.llm import GeminiExtractor
    ex = GeminiExtractor()                  # model lấy từ GEMINI_MODEL, mặc định gemini-3.5-flash-lite
    pred, meta = ex.extract(ocr_text, image_hash)

Cache theo hash(ảnh + văn bản OCR + prompt + model) trong .cache/llm/ -> chạy lại không tốn quota.
meta: latency thật của lời gọi (lấy từ cache nếu có), số token vào/ra, có phải cache không.
"""
from __future__ import annotations

import json
import os
import time

from dotenv import dotenv_values
from pydantic import BaseModel, Field

from app.cache import ROOT, JsonCache, make_key

PROMPT_VERSION = "c-v1"
DEFAULT_MODEL = "gemini-3.5-flash-lite"   # gemini-2.5-flash đã đóng với tài khoản mới

SYSTEM = """Bạn là hệ thống trích xuất dữ liệu từ hoá đơn bán lẻ tiếng Việt.
Đầu vào là văn bản OCR (giữ bố cục cột, có thể sai chính tả/dấu do OCR).
Trả về JSON đúng schema. Quy tắc:
- Chỉ điền thông tin THỰC SỰ có trong văn bản; không có thì để null (items: []). Không bịa.
- merchant: tên cửa hàng/thương hiệu ở đầu hoá đơn (không lấy địa chỉ, số điện thoại, MST).
- date: ngày lập hoá đơn, định dạng YYYY-MM-DD.
- Số tiền là số nguyên VND: "150.000" hoặc "150,000" -> 150000; "16,200.00" -> 16200.
- items: mỗi món một phần tử; name như in trên hoá đơn (sửa lỗi OCR rõ ràng nếu chắc chắn);
  qty mặc định 1; unit_price chỉ điền nếu có in đơn giá; line_total = thành tiền của dòng.
  Không đưa dòng tổng, thuế, giảm giá, tiền khách đưa, tiền thối vào items.
- subtotal: tổng tiền hàng trước giảm giá (chỉ khi có in). discount: số dương, không có thì 0.
- total: số tiền khách phải thanh toán cuối cùng (KHÔNG phải tiền khách đưa hay tiền thối lại).
- payment_method: cash | card | bank_transfer | e_wallet, chỉ khi hoá đơn ghi rõ; không thì null.
- category: food_and_drink (quán ăn, cà phê), groceries (siêu thị, tạp hoá, cửa hàng tiện lợi),
  shopping (quần áo, gia dụng, điện máy), other."""


# Schema gửi cho model: kiểu nguyên thuỷ (string/int) cho dễ tuân thủ; Receipt sẽ chuẩn hoá lại.
class _Item(BaseModel):
    name: str
    qty: float = 1
    unit_price: int | None = None
    line_total: int


class _Receipt(BaseModel):
    merchant: str | None = None
    date: str | None = Field(default=None, description="YYYY-MM-DD")
    items: list[_Item] = Field(default_factory=list)
    subtotal: int | None = None
    discount: int = 0
    total: int | None = None
    payment_method: str | None = Field(default=None, description="cash | card | bank_transfer | e_wallet")
    category: str | None = Field(default=None, description="food_and_drink | groceries | shopping | other")


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or dotenv_values(ROOT / ".env").get("GEMINI_API_KEY") or ""
    key = key.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("Thiếu GEMINI_API_KEY trong .env")
    return key


class GeminiExtractor:
    def __init__(self, model: str | None = None, max_retries: int = 6):
        self.model = model or os.environ.get("GEMINI_MODEL") or dotenv_values(ROOT / ".env").get("GEMINI_MODEL") or DEFAULT_MODEL
        self.cache = JsonCache("llm")
        self.max_retries = max_retries
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=_api_key())
        return self._client

    def _call(self, text: str) -> tuple[str, dict]:
        from google.genai import errors, types
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM, temperature=0.0,
            response_mime_type="application/json", response_schema=_Receipt,
        )
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                t = time.perf_counter()
                r = self.client.models.generate_content(
                    model=self.model, contents=f"Văn bản OCR của hoá đơn:\n<<<\n{text}\n>>>", config=cfg)
                um = r.usage_metadata
                return r.text or "", {
                    "latency": round(time.perf_counter() - t, 3),
                    "in_tokens": getattr(um, "prompt_token_count", 0) or 0,
                    "out_tokens": (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0),
                    "attempts": attempt + 1,
                }
            except errors.APIError as e:
                # 429 hết quota/phút, 5xx quá tải: chờ rồi thử lại; lỗi khác thì dừng
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def extract(self, text: str, image_hash: str = "") -> tuple[dict, dict]:
        key = make_key(PROMPT_VERSION, self.model, SYSTEM, image_hash, text)
        hit = self.cache.get(key)
        if hit is None:
            raw, meta = self._call(text)
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
            cached = False
        else:
            cached = True
        try:
            pred = json.loads(hit["raw"])
        except json.JSONDecodeError:
            pred = {"_parse_error": hit["raw"][:500]}
        return pred, {**hit["meta"], "cached": cached, "model": self.model}
