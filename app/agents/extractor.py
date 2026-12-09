"""Lời gọi model của Extractor agent: ẢNH + văn bản OCR -> Gemini (đa phương thức) -> JSON Receipt.

    from app.agents.extractor import MultimodalExtractor
    ex = MultimodalExtractor()
    pred, meta = ex.extract(image_path, ocr_text)                        # lần đầu
    pred, meta = ex.extract(image_path, ocr_text, feedback=(prev, errs))  # lần thử lại kèm lỗi

Vì sao kết hợp: OCR đọc số và bố cục cột tốt nhưng hay sai dấu tiếng Việt (lỗi hay gặp nhất của C);
ảnh cho model sửa dấu và kiểm tra lại con số. VLM ở đây là Gemini (đọc được ảnh), không phải Qwen-3B:
Qwen chạy ~90 s/ảnh trên máy local và kém hơn ở tuần 2 (xem RESULTS.md).

use_image=False -> chỉ gửi văn bản OCR (giống Baseline C, dùng cho ablation).
Cache theo hash(prompt + model + ảnh + OCR + phản hồi lỗi) trong .cache/agent/.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time

from dotenv import dotenv_values

from app.baselines.llm import DEFAULT_MODEL, _api_key, _Receipt
from app.cache import ROOT, JsonCache, file_hash, make_key
from app.tracing import log_generation
from app.ocr.preprocess import load_image, resize_max

PROMPT_VERSION = "e-v1"

SYSTEM = """Bạn là hệ thống trích xuất dữ liệu từ hoá đơn bán lẻ tiếng Việt.
Đầu vào gồm ẢNH chụp hoá đơn và VĂN BẢN OCR của chính ảnh đó (giữ bố cục cột).
- Văn bản OCR giúp đọc số và thứ tự dòng, nhưng hay sai dấu tiếng Việt và đôi khi đọc nhầm chữ số.
- Ảnh là nguồn đúng: khi OCR và ảnh khác nhau, tin vào ảnh. Dùng ảnh để sửa dấu tên cửa hàng, tên món.
Trả về JSON đúng schema. Quy tắc:
- Chỉ điền thông tin THỰC SỰ in trên hoá đơn; không có thì để null (items: []). Không bịa, không tự tính.
- merchant: tên cửa hàng/thương hiệu ở đầu hoá đơn (không lấy địa chỉ, số điện thoại, MST), viết đúng dấu.
- date: ngày lập hoá đơn, định dạng YYYY-MM-DD.
- Số tiền là số nguyên VND: "150.000" hoặc "150,000" -> 150000; "16,200.00" -> 16200.
- items: mỗi món một phần tử; name như in trên hoá đơn; qty mặc định 1; line_total = thành tiền của dòng.
  unit_price: CHỈ điền khi hoá đơn in đơn giá của dòng đó. Nếu dòng chỉ in số lượng và thành tiền
  thì unit_price = null — KHÔNG tự chia thành tiền cho số lượng.
  Không đưa dòng tổng, thuế, giảm giá, tiền khách đưa, tiền thối vào items.
- subtotal: tổng tiền hàng trước giảm giá, CHỈ khi hoá đơn có in dòng này; không thì null (không tự cộng).
- discount: số dương, không có thì 0.
- total: số tiền khách phải thanh toán cuối cùng (KHÔNG phải tiền khách đưa hay tiền thối lại).
- payment_method: cash | card | bank_transfer | e_wallet, chỉ khi hoá đơn ghi rõ; không thì null.
- category: food_and_drink (quán ăn, cà phê), groceries (siêu thị, tạp hoá, cửa hàng tiện lợi),
  shopping (quần áo, gia dụng, điện máy), other."""

RETRY = """Lần trích xuất trước cho kết quả sau:
{prev}
Bước kiểm tra tự động phát hiện lỗi:
{errors}
Hãy nhìn lại ẢNH, đọc lại đúng các con số và dòng món liên quan (có thể đã đọc nhầm chữ số, bỏ sót
hoặc thừa một dòng, lấy nhầm tiền khách đưa làm total, quên giảm giá), rồi trả về JSON đã sửa.
KHÔNG được sửa số chỉ để phép tính khớp: nếu hoá đơn thực sự in như vậy thì giữ nguyên giá trị đã in."""


def _model_name(model: str | None) -> str:
    return model or os.environ.get("GEMINI_MODEL") or dotenv_values(ROOT / ".env").get("GEMINI_MODEL") or DEFAULT_MODEL


def _jpeg(path, max_side: int) -> bytes:
    from PIL import Image
    img, _ = resize_max(load_image(path), max_side, max_upscale=1.0)
    buf = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def user_prompt(ocr_text: str, feedback: tuple[dict, list[str]] | None = None) -> str:
    s = f"Văn bản OCR của hoá đơn:\n<<<\n{ocr_text}\n>>>"
    if feedback:
        prev, errors = feedback
        s += "\n\n" + RETRY.format(prev=json.dumps(prev, ensure_ascii=False),
                                   errors="\n".join(f"- {e}" for e in errors))
    return s


class MultimodalExtractor:
    def __init__(self, model: str | None = None, use_image: bool = True, max_side: int = 1600,
                 max_retries: int = 8, cache_only: bool = False):
        self.model = _model_name(model)
        self.use_image, self.max_side, self.max_retries = use_image, max_side, max_retries
        self.cache_only = cache_only     # True: không gọi API, thiếu cache thì báo lỗi (xem phần nào còn thiếu)
        self.cache = JsonCache("agent")
        self._client = None
        self._lock = threading.Lock()

    @property
    def client(self):
        # chạy đa luồng: chỉ tạo 1 client (client thừa bị thu hồi sẽ đóng kết nối luồng khác đang dùng)
        with self._lock:
            if self._client is None:
                from google import genai
                self._client = genai.Client(api_key=_api_key())
            return self._client

    def _call(self, contents) -> tuple[str, dict]:
        from google.genai import errors, types
        cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                          response_mime_type="application/json", response_schema=_Receipt)
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                t = time.perf_counter()
                r = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
                um = r.usage_metadata
                return r.text or "", {
                    "latency": round(time.perf_counter() - t, 3),
                    "in_tokens": getattr(um, "prompt_token_count", 0) or 0,
                    "out_tokens": (getattr(um, "candidates_token_count", 0) or 0)
                    + (getattr(um, "thoughts_token_count", 0) or 0),
                }
            except errors.APIError as e:
                # 429 hết quota/phút, 5xx quá tải: chờ rồi thử lại (lỗi mạng của API, KHÁC vòng retry của agent).
                # 429 hết quota NGÀY: chờ vài phút cũng vô ích -> báo luôn.
                if e.code == 429 and "per day" in str(e):
                    raise
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def extract(self, image_path, ocr_text: str, feedback: tuple[dict, list[str]] | None = None
                ) -> tuple[dict, dict]:
        text = user_prompt(ocr_text, feedback)
        key = make_key(PROMPT_VERSION, self.model, SYSTEM, self.use_image, self.max_side,
                       file_hash(image_path), text)
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached and self.cache_only:
            raise LookupError("chưa có trong cache (cache_only)")
        if not cached:
            from google.genai import types
            contents = [text]
            if self.use_image:
                contents = [types.Part.from_bytes(data=_jpeg(image_path, self.max_side), mime_type="image/jpeg"),
                            text]
            raw, meta = self._call(contents)
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
        try:
            pred = json.loads(hit["raw"])
        except json.JSONDecodeError:
            pred = {"_parse_error": hit["raw"][:500]}
        meta = {**hit["meta"], "cached": cached, "model": self.model}
        log_generation("extract_llm", self.model, text, pred, meta)   # ảnh không gửi lên Langfuse
        return pred, meta
