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


# ---------------------------------------------------------------------------
# Model mở tự host (Ollama, chỉ văn bản OCR): cùng vòng self-check + retry của agent, cùng prompt RETRY.
# Schema CHẶT hơn bản Gemini: giá trị liệt kê là enum ràng buộc (Ollama sinh theo grammar -> không thể ra
# "CK ngân hàng"), ngày theo mẫu YYYY-MM-DD. Ngày sai (tháng 19) vẫn lọt grammar -> Pydantic bắt -> retry.
# ---------------------------------------------------------------------------
SYSTEM_TEXT = (SYSTEM
               .replace("Đầu vào gồm ẢNH chụp hoá đơn và VĂN BẢN OCR của chính ảnh đó (giữ bố cục cột).",
                        "Đầu vào là VĂN BẢN OCR của hoá đơn (giữ bố cục cột).")
               .replace("- Văn bản OCR giúp đọc số và thứ tự dòng, nhưng hay sai dấu tiếng Việt và đôi khi đọc nhầm chữ số.\n"
                        "- Ảnh là nguồn đúng: khi OCR và ảnh khác nhau, tin vào ảnh. Dùng ảnh để sửa dấu tên cửa hàng, tên món.\n",
                        "- Văn bản OCR hay sai dấu tiếng Việt và đôi khi đọc nhầm chữ số: sửa lỗi dấu rõ ràng nếu chắc chắn.\n")
               .replace("Hãy nhìn lại ẢNH, đọc lại", "Hãy đọc lại"))
assert SYSTEM_TEXT != SYSTEM and "ẢNH" not in SYSTEM_TEXT, "SYSTEM đổi -> cập nhật SYSTEM_TEXT"
RETRY_TEXT = RETRY.replace("Hãy nhìn lại ẢNH, đọc lại", "Hãy đọc lại văn bản OCR,")


def _strict_schema():
    from typing import Literal

    from pydantic import BaseModel, Field

    from app.baselines.llm import _Item

    class StrictReceipt(BaseModel):
        merchant: str | None = None
        date: str | None = Field(default=None, pattern=r"^20\d\d-[01]\d-[0-3]\d$")
        items: list[_Item] = Field(default_factory=list)
        subtotal: int | None = None
        discount: int = 0
        total: int | None = None
        payment_method: Literal["cash", "card", "bank_transfer", "e_wallet"] | None = None
        category: Literal["food_and_drink", "groceries", "shopping", "other"] | None = None
    return StrictReceipt


def model_labels() -> dict:
    """Tên model đang dùng cho trích xuất và hỏi đáp (hiển thị ở UI / /health)."""
    from app.llm import provider_from_env
    from app.llm.ollama import DEFAULT_MODEL as OLLAMA_DEFAULT, _env
    if provider_from_env() == "ollama":
        chat = _env("OLLAMA_MODEL", OLLAMA_DEFAULT)
        return {"provider": "ollama", "extract_model": _env("OLLAMA_EXTRACT_MODEL", chat), "chat_model": chat}
    return {"provider": "gemini", "extract_model": _model_name(None),
            "chat_model": os.environ.get("ANALYST_MODEL") or _model_name(None)}


def make_extractor(provider: str | None = None):
    """LLM_PROVIDER=ollama -> Qwen tự host (OLLAMA_EXTRACT_MODEL, vd. bản fine-tune qwen-receipt-sft;
    mặc định OLLAMA_MODEL), chỉ đọc văn bản OCR. Ngược lại -> Gemini đọc ảnh + OCR."""
    from app.llm import provider_from_env
    if (provider or provider_from_env()) == "ollama":
        return OllamaExtractor(model=model_labels()["extract_model"])
    return MultimodalExtractor()


class OllamaExtractor:
    """Cùng interface với MultimodalExtractor (extract(image_path, ocr_text, feedback)) -> cắm thẳng vào graph."""
    use_image = False

    def __init__(self, model: str | None = None, cache_only: bool = False):
        from app.llm.ollama import OllamaJSON
        self.llm = OllamaJSON(namespace="agent_ollama", model=model, cache_only=cache_only)
        self.model = self.llm.model
        self.schema = _strict_schema()

    def extract(self, image_path, ocr_text: str, feedback: tuple[dict, list[str]] | None = None
                ) -> tuple[dict, dict]:
        s = f"Văn bản OCR của hoá đơn:\n<<<\n{ocr_text}\n>>>"
        if feedback:
            prev, errors = feedback
            s += "\n\n" + RETRY_TEXT.format(prev=json.dumps(prev, ensure_ascii=False),
                                            errors="\n".join(f"- {e}" for e in errors))
        return self.llm.generate(SYSTEM_TEXT, s, self.schema)


# ---------------------------------------------------------------------------
# Chọn model trích xuất trên giao diện. VLM (đọc thẳng ảnh) được bọc cho cùng interface với agent;
# VLM giải mã tham lam nên thử lại cho cùng kết quả -> agent chạy với max_retries=0, bỏ qua bước OCR.
# Mỗi lúc chỉ giữ 1 VLM trên GPU (6 GB không chứa nổi cả hai).
# ---------------------------------------------------------------------------
VLM_KEYS = ("qwen-vl-3b", "vintern-1b")


def extractor_choices() -> dict[str, str]:
    """key -> nhãn hiển thị. Model mặc định (theo LLM_PROVIDER) đứng đầu."""
    from app.llm import provider_from_env
    from app.llm.ollama import DEFAULT_MODEL as OLLAMA_DEFAULT, _env
    text = {"ollama": f"Qwen2.5-7B — đọc văn bản OCR ({_env('OLLAMA_EXTRACT_MODEL', _env('OLLAMA_MODEL', OLLAMA_DEFAULT))})"}
    if _api_key_present():
        text["gemini"] = f"Gemini — đọc ảnh + OCR ({_model_name(None)})"
    if provider_from_env() == "gemini" and "gemini" in text:
        text = {"gemini": text.pop("gemini"), **text}
    return {**text,
            "qwen-vl-3b": "Qwen2.5-VL-3B — đọc thẳng ảnh (GPU, 4-bit)",
            "vintern-1b": "Vintern-1B-v3.5 — đọc thẳng ảnh (GPU)"}


def _api_key_present() -> bool:
    try:
        return bool(_api_key())
    except Exception:  # noqa: BLE001
        return False


class VLMAgentExtractor:
    """Bọc VLM (extract(image_path) -> (dict, meta)) thành interface của agent."""
    use_image = True

    def __init__(self, vlm):
        self.vlm = vlm
        self.model = vlm.model

    def extract(self, image_path, ocr_text: str = "", feedback=None) -> tuple[dict, dict]:
        return self.vlm.extract(image_path)


_GPU_SLOT: dict = {}
_GPU_LOCK = __import__("threading").Lock()


def _vlm(key: str):
    with _GPU_LOCK:                                       # nạp sẵn lúc khởi động và request không nạp chồng nhau
        return _vlm_locked(key)


def preload(key: str) -> float:
    """Nạp model lên GPU/RAM trước (API gọi lúc khởi động) -> lần trích xuất đầu không phải chờ. -> giây."""
    import time
    t = time.perf_counter()
    if key in VLM_KEYS:
        m = _vlm(key)
        m._load()
    elif key == "ollama":
        from app.llm.ollama import OllamaJSON
        llm = OllamaJSON(namespace="agent_ollama", model=model_labels()["extract_model"])
        import json
        import urllib.request
        body = {"model": llm.model, "keep_alive": -1}          # nạp vào RAM và giữ luôn (không tự giải phóng)
        urllib.request.urlopen(urllib.request.Request(f"{llm.url}/api/generate", data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=600).read()
    return round(time.perf_counter() - t, 1)


def _vlm_locked(key: str):
    if key not in _GPU_SLOT:
        for old in list(_GPU_SLOT):                       # giải phóng VLM khác trước khi nạp model mới
            _GPU_SLOT.pop(old)
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        if key == "qwen-vl-3b":
            from app.baselines.vlm_hf import HFVLMExtractor
            _GPU_SLOT[key] = HFVLMExtractor()
        else:
            from app.baselines.vintern import VinternExtractor
            _GPU_SLOT[key] = VinternExtractor()
    return _GPU_SLOT[key]


def make_extractor_by_key(key: str):
    if key == "ollama":
        return OllamaExtractor(model=model_labels()["extract_model"] if model_labels()["provider"] == "ollama"
                               else None)
    if key == "gemini":
        return MultimodalExtractor()
    if key in VLM_KEYS:
        return _LazyVLM(key)
    raise ValueError(f"model không hỗ trợ: {key!r}")


class _LazyVLM(VLMAgentExtractor):
    """Chỉ nạp VLM lên GPU ở lần gọi đầu (và nạp lại nếu đã bị VLM khác chiếm chỗ)."""

    def __init__(self, key: str):
        self.key = key
        self.model = key

    def extract(self, image_path, ocr_text: str = "", feedback=None) -> tuple[dict, dict]:
        return _vlm(self.key).extract(image_path)
