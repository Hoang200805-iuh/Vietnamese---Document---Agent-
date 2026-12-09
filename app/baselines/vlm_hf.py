"""Baseline B (bản GPU): ảnh -> Qwen2.5-VL-3B-Instruct qua Hugging Face transformers + torch CUDA -> JSON.

    from app.baselines.vlm_hf import HFVLMExtractor
    pred, meta = HFVLMExtractor().extract("data/synth/images/synth_0001.jpg")

Vì sao có bản này bên cạnh vlm.py (Ollama): Ollama 0.40 cần driver NVIDIA mới hơn 546.92 để chạy CUDA.
Số liệu Baseline B trong RESULTS.md chạy bản này trên Colab/Kaggle (T4 16 GB, fp16, không lượng tử hoá)
bằng colab/run_vlm.py. Trên GPU 6 GB dùng quant='nf4'. Số liệu KHÔNG giống hệt bản GGUF Q4_K_M của Ollama.

Dùng CHUNG với vlm.py: system prompt, khung JSON, kích thước ảnh (cạnh dài 1280px), giải mã tham lam
(tương đương temperature=0), bước cắt khối JSON + đổi tên khoá đồng nghĩa (coerce_receipt).
Cache theo hash(ảnh + prompt + model + cấu hình) trong .cache/vlm_hf/.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from app.baselines.vlm import SYSTEM, TEMPLATE, coerce_receipt, parse_json_block
from app.cache import CACHE_DIR, JsonCache, file_hash, make_key
from app.ocr.preprocess import load_image, resize_max

PROMPT_VERSION = "b-v4"          # cùng prompt với bản Ollama
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


class HFVLMExtractor:
    def __init__(self, model: str | None = None, max_side: int = 1280, max_new_tokens: int = 2048,
                 quant: str = "nf4", dtype: str = "bfloat16"):
        """quant: 'nf4' (bitsandbytes 4-bit, vừa GPU 6 GB) | 'none' (giữ nguyên trọng số, cần ~8 GB VRAM).
        dtype: 'bfloat16' (GPU Ampere trở lên) | 'float16' (T4 trên Colab/Kaggle không hỗ trợ bf16)."""
        self.model_id = model or os.environ.get("VLM_HF_MODEL") or DEFAULT_MODEL
        self.max_side, self.max_new_tokens, self.quant, self.dtype = max_side, max_new_tokens, quant, dtype
        self.model = f"{self.model_id} ({quant}, {dtype})"
        self.cache = JsonCache("vlm_hf")
        self._model = self._processor = None

    @property
    def quantized_dir(self) -> Path:
        """Bản đã lượng tử hoá NF4 lưu sẵn (~2,5 GB thay vì đọc 7,5 GB rồi lượng tử lại mỗi lần nạp)."""
        return CACHE_DIR / "models" / (self.model_id.replace("/", "__") + f"-{self.quant}-{self.dtype}")

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        dt = getattr(torch, self.dtype)
        qdir = self.quantized_dir
        if self.quant == "nf4" and (qdir / "config.json").exists():
            # cùng trọng số NF4 như lượng tử lúc nạp (bitsandbytes lưu nguyên khối 4-bit) -> kết quả không đổi
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                qdir, dtype=dt, device_map="cuda:0", attn_implementation="sdpa").eval()
            self._processor = AutoProcessor.from_pretrained(self.model_id)   # tokenizer gốc (bản lưu lại lệch regex)
            return
        q = None
        if self.quant == "nf4":
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dt)
        elif self.quant != "none":
            raise ValueError(f"quant không hỗ trợ: {self.quant!r}")
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, quantization_config=q, dtype=dt, device_map="cuda:0",
            attn_implementation="sdpa").eval()
        self._processor = AutoProcessor.from_pretrained(self.model_id)

    def save_quantized(self) -> Path:
        """Lưu bản NF4 để các lần nạp sau nhanh hơn: python -m app.baselines.vlm_hf --save-quantized"""
        self._load()
        qdir = self.quantized_dir
        qdir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(qdir)
        self._processor.save_pretrained(qdir)
        return qdir

    def _call(self, image_path) -> tuple[str, dict]:
        import torch
        from PIL import Image
        self._load()
        t = time.perf_counter()
        img, _ = resize_max(load_image(image_path), self.max_side, max_upscale=1.0)
        pil = Image.fromarray(img[:, :, ::-1])
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": "Trích xuất dữ liệu hoá đơn trong ảnh.\n" + TEMPLATE}]},
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[pil], return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1]:]
        raw = self._processor.decode(gen, skip_special_tokens=True)
        torch.cuda.synchronize()
        return raw, {"latency": round(time.perf_counter() - t, 3), "in_tokens": int(inputs["input_ids"].shape[1]),
                     "out_tokens": int(gen.shape[0])}

    def extract(self, image_path) -> tuple[dict, dict]:
        key = make_key(PROMPT_VERSION, self.model, SYSTEM, TEMPLATE, file_hash(image_path), self.max_side,
                       self.max_new_tokens)
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached:
            raw, meta = self._call(image_path)
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
        pred, schema_ok = coerce_receipt(parse_json_block(hit["raw"]))
        return pred, {**hit["meta"], "cached": cached, "model": self.model, "raw_schema_ok": schema_ok}


if __name__ == "__main__":
    import sys
    if "--save-quantized" in sys.argv:
        print("Đã lưu:", HFVLMExtractor().save_quantized())
