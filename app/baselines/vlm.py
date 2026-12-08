"""Baseline B: ảnh hoá đơn -> VLM chạy local (Ollama, mặc định Qwen2.5-VL-3B GGUF) -> JSON theo schema Receipt.

    from app.baselines.vlm import OllamaVLMExtractor
    pred, meta = OllamaVLMExtractor().extract("data/synth/images/synth_0001.jpg")

Không qua OCR: model tự đọc ảnh. Đầu ra: khung JSON trong prompt, cắt khối {...} từ câu trả lời,
đổi tên khoá đồng nghĩa + bỏ khoá lạ (coerce_receipt) rồi mới chấm.
Cache theo hash(ảnh + prompt + model + kích thước ảnh) trong .cache/vlm/.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

from app.baselines.llm import SYSTEM as _LLM_RULES
from app.cache import JsonCache, file_hash, make_key
from app.ocr.preprocess import load_image, resize_max

PROMPT_VERSION = "b-v4"
# Bản GGUF gốc của llama.cpp. KHÔNG dùng "qwen2.5vl:3b" của thư viện Ollama: file định dạng cũ bị
# runner llama.cpp (Ollama 0.40) chuyển đổi lúc nạp và encoder ảnh trên CUDA ra rác ("8888...") với nhiều ảnh.
DEFAULT_MODEL = "hf.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF:Q4_K_M"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

# dùng chung bộ quy tắc với Baseline C, chỉ đổi mô tả đầu vào: ảnh thay cho văn bản OCR
SYSTEM = _LLM_RULES.replace(
    "Đầu vào là văn bản OCR (giữ bố cục cột, có thể sai chính tả/dấu do OCR).",
    "Đầu vào là ảnh chụp hoá đơn (có thể nghiêng, mờ, bóng đổ).",
)


# KHÔNG dùng `format` (JSON schema hay "json") của Ollama: llama.cpp trong Ollama 0.40.21 lỗi
# "Unexpected empty grammar stack after accepting piece" với qwen2.5vl và trả về phản hồi RỖNG.
# Thay vào đó: mẫu khung JSON trong prompt, cắt khối {...} từ câu trả lời, Pydantic kiểm tra lại.
# Output hỏng -> tính là parse lỗi khi chấm (phản ánh đúng độ tin cậy của baseline).
TEMPLATE = """Trả về đúng 1 object JSON với các khoá sau (không thêm khoá khác):
{"merchant": string|null, "date": "YYYY-MM-DD"|null,
 "items": [{"name": string, "qty": number, "unit_price": integer|null, "line_total": integer}],
 "subtotal": integer|null, "discount": integer, "total": integer|null,
 "payment_method": "cash"|"card"|"bank_transfer"|"e_wallet"|null,
 "category": "food_and_drink"|"groceries"|"shopping"|"other"|null}
Số tiền viết dạng số nguyên, không dấu chấm/phẩy (ví dụ 150000)."""


def _encode(path, max_side: int) -> str:
    """Thu ảnh về max_side (ảnh lớn tốn VRAM/token mà không đọc tốt hơn) -> JPEG base64."""
    from PIL import Image
    img, _ = resize_max(load_image(path), max_side, max_upscale=1.0)
    buf = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def parse_json_block(raw: str) -> dict:
    """Lấy object JSON từ câu trả lời tự do (có thể bọc ```json ... ``` hoặc kèm lời giải thích)."""
    a, b = raw.find("{"), raw.rfind("}")
    if a != -1 and b > a:
        try:
            v = json.loads(raw[a:b + 1])
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    return {"_parse_error": raw[:500]}


# Model 3B hay dùng tên khoá đồng nghĩa thay cho tên trong khung JSON. Đổi tên là thao tác cơ học,
# KHÔNG suy luận giá trị: model vẫn phải tự đọc đúng con số thì mới được điểm.
ITEM_ALIASES = {"quantity": "qty", "so_luong": "qty", "price": "unit_price", "unitprice": "unit_price",
                "total": "line_total", "total_price": "line_total", "amount": "line_total", "thanh_tien": "line_total"}
TOP_ALIASES = {"total_amount": "total", "store": "merchant", "store_name": "merchant", "merchant_name": "merchant"}
_TOP_DEFAULTS = {"merchant": None, "date": None, "items": [], "subtotal": None, "discount": 0, "total": None,
                 "payment_method": None, "category": None}


def coerce_receipt(d: dict) -> tuple[dict, bool]:
    """Làm sạch output tự do của VLM cho khớp schema Receipt. Trả về (dict, output gốc đã đúng schema chưa).

    1. Đổi tên khoá đồng nghĩa (chỉ khi khoá chuẩn chưa có), bỏ khoá lạ.
    2. Validate; trường cấp trên nào sai thì đặt về mặc định (null/0), dòng món nào sai thì bỏ dòng đó.
    Không bao giờ tự tính hay đoán giá trị mới.
    """
    from pydantic import ValidationError

    from app.schemas import Receipt
    try:
        Receipt.model_validate(d)
        return d, True
    except ValidationError:
        pass
    if "_parse_error" in d:
        return d, False
    out = {}
    for k, v in d.items():
        k2 = TOP_ALIASES.get(k, k)
        if k2 in _TOP_DEFAULTS and k2 not in out and (k2 == k or k2 not in d):
            out[k2] = v
    items = []
    for it in out.get("items") or []:
        if not isinstance(it, dict):
            continue
        clean = {}
        for k, v in it.items():
            k2 = ITEM_ALIASES.get(k, k)
            if k2 in ("name", "qty", "unit_price", "line_total") and k2 not in clean and (k2 == k or k2 not in it):
                clean[k2] = v
        items.append(clean)
    out["items"] = items
    for _ in range(20):
        try:
            return Receipt.model_validate(out).model_dump(mode="json"), False
        except ValidationError as e:
            bad_items = set()
            for er in e.errors():
                loc = er["loc"]
                if loc[0] == "items" and len(loc) > 1 and isinstance(loc[1], int):
                    bad_items.add(loc[1])
                elif loc[0] == "items":
                    out["items"] = []
                else:
                    out[loc[0]] = _TOP_DEFAULTS.get(loc[0])
            if bad_items:
                out["items"] = [it for i, it in enumerate(out["items"]) if i not in bad_items]
    return d, False


class OllamaVLMExtractor:
    def __init__(self, model: str | None = None, max_side: int = 1280, num_ctx: int = 8192, timeout: int = 300):
        self.model = model or os.environ.get("VLM_MODEL") or DEFAULT_MODEL
        self.max_side, self.num_ctx, self.timeout = max_side, num_ctx, timeout
        self.cache = JsonCache("vlm")

    def _call(self, image_b64: str) -> tuple[str, dict]:
        body = {
            "model": self.model, "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 2048},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Trích xuất dữ liệu hoá đơn trong ảnh.\n" + TEMPLATE, "images": [image_b64]},
            ],
        }
        req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        out, last_err = {}, None
        for attempt in range(4):
            t = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
            except urllib.error.HTTPError as e:
                body = e.read()[:300].decode(errors="replace")
                # 500 "token repeat limit reached" = model lặp vô hạn: đó là lỗi CỦA model, không thử lại;
                # trả rỗng -> chấm là parse lỗi (và được cache vì temperature=0 thì lần sau cũng vậy)
                if "repeat limit" in body:
                    return "", {"latency": round(time.perf_counter() - t, 3), "in_tokens": 0, "out_tokens": 0,
                                "error": body[:200]}
                # lỗi khác (llama-server crash, hết VRAM, model chưa pull...) là lỗi HẠ TẦNG: dừng hẳn,
                # KHÔNG cache, để không chấm nhầm thành output rỗng của model
                raise RuntimeError(f"Ollama HTTP {e.code}: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e   # lỗi kết nối tạm thời trên Windows (WinError 10060): chờ rồi thử lại
                time.sleep(5 * (attempt + 1))
                continue
            if out.get("message", {}).get("content", "").strip():
                break
            if out.get("done_reason") == "stop" and attempt >= 1:
                # model chủ động kết thúc với câu trả lời rỗng, lặp lại ở lần thử 2 (temperature=0 nên tất định):
                # đó là output CỦA model -> trả rỗng, chấm là output hỏng
                return "", {"latency": round(time.perf_counter() - t, 3), "in_tokens": out.get("prompt_eval_count", 0),
                            "out_tokens": out.get("eval_count", 0), "error": "empty response (done_reason=stop)"}
            time.sleep(2)  # phản hồi rỗng = có thể lỗi tạm phía server: thử lại
        else:
            raise RuntimeError(f"Ollama lỗi sau 4 lần thử: {last_err or out.get('done_reason')!r}")
        return out["message"]["content"], {
            "latency": round(time.perf_counter() - t, 3),
            "in_tokens": out.get("prompt_eval_count", 0), "out_tokens": out.get("eval_count", 0),
        }

    def extract(self, image_path) -> tuple[dict, dict]:
        key = make_key(PROMPT_VERSION, self.model, SYSTEM, file_hash(image_path), self.max_side, self.num_ctx)
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached:
            raw, meta = self._call(_encode(image_path, self.max_side))
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
        pred, schema_ok = coerce_receipt(parse_json_block(hit["raw"]))
        return pred, {**hit["meta"], "cached": cached, "model": self.model, "raw_schema_ok": schema_ok}
