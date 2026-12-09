"""Ảnh -> Vintern-1B-v3.5 (5CD-AI, VLM tiếng Việt 1B dựa trên InternVL2.5-1B) -> JSON hoá đơn.

    from app.baselines.vintern import VinternExtractor
    pred, meta = VinternExtractor().extract("data/synth/images/synth_0001.jpg")
    python scripts/run_baseline.py --method vintern --split dev

Đọc THẲNG ảnh (không cần OCR) -> 1 lời gọi, chạy được trên GPU 6 GB bằng torch (bf16, ~2 GB VRAM).
LƯU Ý:
  - License CC BY-NC 4.0 (chỉ phi thương mại).
  - Model được train trên Viet-Receipt-VQA = ảnh MC-OCR 2021 -> rất có thể ĐÃ THẤY ảnh MC-OCR dev/test của
    dự án. Điểm MC-OCR của model này KHÔNG đáng tin; chỉ điểm trên hoá đơn tổng hợp là so sánh công bằng.
  - Cần trust_remote_code (code InternVL trong repo, đã đọc lại: không gọi mạng/hệ thống).
Dùng CHUNG prompt quy tắc + khung JSON + coerce_receipt với baseline VLM (vlm.py), giải mã tham lam.
Tiền xử lý ảnh: chia ô 448x448 động + ảnh thu nhỏ (theo model card InternVL).
"""
from __future__ import annotations

import os
import time

from app.baselines.vlm import SYSTEM, TEMPLATE, coerce_receipt, parse_json_block
from app.cache import JsonCache, file_hash, make_key

PROMPT_VERSION = "vt-v1"
DEFAULT_MODEL = "5CD-AI/Vintern-1B-v3_5"
REVISION = "21c17f9e35d829484ee4520338462b6fcde178e5"   # ghim bản code đã đọc lại
PROMPT = "<image>\nTrích xuất dữ liệu hoá đơn trong ảnh.\n" + TEMPLATE
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _tiles(img, max_num: int, size: int = 448):
    """Chia ảnh thành lưới ô size x size gần tỉ lệ gốc nhất (1..max_num ô) + 1 ảnh thu nhỏ."""
    w, h = img.size
    ratio = w / h
    grids = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                    if 1 <= i * j <= max_num}, key=lambda g: g[0] * g[1])
    best, best_diff = (1, 1), float("inf")
    for g in grids:
        diff = abs(ratio - g[0] / g[1])
        if diff < best_diff or (diff == best_diff and w * h > 0.5 * size * size * g[0] * g[1]):
            best, best_diff = g, diff
    cols, rows = best
    resized = img.resize((size * cols, size * rows))
    out = [resized.crop((c * size, r * size, (c + 1) * size, (r + 1) * size))
           for r in range(rows) for c in range(cols)]
    if len(out) > 1:
        out.append(img.resize((size, size)))
    return out


MONEY = ("unit_price", "line_total")
TOP_MONEY = ("subtotal", "discount", "total")


def fix_vintern(d: dict) -> dict:
    """Sửa 2 lỗi hệ thống của Vintern (quan sát trên ảnh mẫu, KHÔNG chỉnh theo test):
    - viết hoa khoá ("Merchant") -> chữ thường;
    - đọc "28.000" như số thập phân 28.0 -> số tiền VND < 1000 hoặc có phần lẻ thì nhân 1000."""
    if not isinstance(d, dict) or "_parse_error" in d:
        return d

    def money(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v and (v < 1000 or v != int(v)):
            return int(round(v * 1000))
        return v
    out = {str(k).lower(): v for k, v in d.items()}
    for k in TOP_MONEY:
        out[k] = money(out.get(k)) if k in out else None
    for k in ("subtotal", "total"):        # Vintern ghi 0 khi hoá đơn không in dòng này -> coi là không có
        if out.get(k) == 0:
            out[k] = None
    items = []
    for it in out.get("items") or []:
        if isinstance(it, dict):
            it = {str(k).lower(): v for k, v in it.items()}
            for k in MONEY:
                if k in it:
                    it[k] = money(it[k])
        items.append(it)
    if "items" in out:
        out["items"] = items
    return {k: v for k, v in out.items() if v is not None or k in d or k.capitalize() in d}


class VinternExtractor:
    def __init__(self, model: str | None = None, max_num: int = 6, max_new_tokens: int = 1536,
                 repetition_penalty: float = 1.05, dtype: str = "bfloat16"):
        self.model_id = model or os.environ.get("VINTERN_MODEL") or DEFAULT_MODEL
        self.max_num, self.max_new_tokens, self.rp, self.dtype = max_num, max_new_tokens, repetition_penalty, dtype
        self.model = f"{self.model_id} (tiles≤{max_num}, rp {repetition_penalty})"
        self.cache = JsonCache("vintern")
        self._model = self._tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        rev = REVISION if self.model_id == DEFAULT_MODEL else None
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dt = torch.float32
        if dev == "cuda":   # T4 (Colab) không có bf16 -> fp16
            dt = torch.bfloat16 if self.dtype == "bfloat16" and torch.cuda.is_bf16_supported() else torch.float16
        self._model = AutoModel.from_pretrained(self.model_id, revision=rev, dtype=dt, low_cpu_mem_usage=True,
                                                trust_remote_code=True, use_flash_attn=False).eval().to(dev)
        self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=rev, trust_remote_code=True, use_fast=False)
        self._model.system_message = SYSTEM
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        self._tf = T.Compose([T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                              T.Normalize(MEAN, STD)])

    def _call(self, image_path) -> tuple[str, dict]:
        import torch
        from PIL import Image
        self._load()
        t = time.perf_counter()
        img = Image.open(image_path).convert("RGB")
        px = torch.stack([self._tf(x) for x in _tiles(img, self.max_num)])
        px = px.to(self._model.device, dtype=next(self._model.parameters()).dtype)
        q = PROMPT
        cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                   repetition_penalty=self.rp)
        with torch.inference_mode():
            raw = self._model.chat(self._tok, px, q, cfg)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return raw, {"latency": round(time.perf_counter() - t, 3), "in_tokens": 0,
                     "out_tokens": len(self._tok(raw).input_ids), "tiles": int(px.shape[0])}

    def _key(self, image_path) -> str:
        return make_key(PROMPT_VERSION, self.model, SYSTEM, TEMPLATE, file_hash(image_path), self.max_new_tokens)

    def run_batch(self, image_paths: list, batch_size: int = 8) -> int:
        """Chạy theo lô (batch_chat) cho các ảnh CHƯA có trong cache -> ghi cache. Trả về số ảnh đã chạy."""
        import torch
        from PIL import Image
        todo = [p for p in image_paths if self.cache.get(self._key(p)) is None]
        if not todo:
            return 0
        self._load()
        q = PROMPT
        dtype = next(self._model.parameters()).dtype
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            t = time.perf_counter()
            pxs = [torch.stack([self._tf(x) for x in _tiles(Image.open(p).convert("RGB"), self.max_num)])
                   for p in chunk]
            px = torch.cat(pxs).to(self._model.device, dtype=dtype)
            cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                       repetition_penalty=self.rp)
            with torch.inference_mode():
                outs = self._model.batch_chat(self._tok, px, [q] * len(chunk), cfg,
                                              num_patches_list=[x.shape[0] for x in pxs])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = round((time.perf_counter() - t) / len(chunk), 3)   # thời gian chia đều cho mỗi ảnh trong lô
            for p, raw, x in zip(chunk, outs, pxs):
                self.cache.set(self._key(p), {"raw": raw, "meta": {
                    "latency": dt, "in_tokens": 0, "out_tokens": len(self._tok(raw).input_ids),
                    "tiles": int(x.shape[0]), "batch": len(chunk)}})
            print(f"  {min(i + batch_size, len(todo))}/{len(todo)}  {dt:.1f}s/ảnh", flush=True)
        return len(todo)

    def extract(self, image_path) -> tuple[dict, dict]:
        key = self._key(image_path)
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached:
            raw, meta = self._call(image_path)
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
        pred, schema_ok = coerce_receipt(fix_vintern(parse_json_block(hit["raw"])))
        return pred, {**hit["meta"], "cached": cached, "model": self.model, "raw_schema_ok": schema_ok}
