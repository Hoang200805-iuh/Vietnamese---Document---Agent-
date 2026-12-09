"""Client model mở tự host qua Ollama, CÙNG interface với GeminiJSON (đổi model bằng 1 biến cấu hình).

    from app.llm.ollama import OllamaJSON
    llm = OllamaJSON(namespace="llm_ollama")             # model lấy từ OLLAMA_MODEL
    data, meta = llm.generate(system, prompt, ResponseModel)

Structured output: gửi JSON schema của ResponseModel vào trường `format` của Ollama (grammar-constrained
decoding) -> output luôn là JSON đúng khung. Nếu vẫn hỏng thì cắt khối {...} như Baseline B.
Cache theo hash(model + system + prompt + schema) trong .cache/<namespace>/ như GeminiJSON.
Chi phí API = 0; latency là thời gian thật trên GPU local (ghi trong meta, lưu cùng cache).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from dotenv import dotenv_values

from app.cache import ROOT, JsonCache, make_key
from app.tracing import log_generation

DEFAULT_MODEL = "qwen2.5:7b-instruct-q4_K_M"


def _env(var: str, default: str) -> str:
    return {**dotenv_values(ROOT / ".env"), **os.environ}.get(var) or default


class OllamaJSON:
    provider = "ollama"

    def __init__(self, namespace: str, model: str | None = None, cache_only: bool = False,
                 num_ctx: int = 8192, timeout: float = 300.0):
        self.model = model or _env("OLLAMA_MODEL", DEFAULT_MODEL)
        self.url = _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.cache = JsonCache(namespace)
        self.cache_only, self.num_ctx, self.timeout = cache_only, num_ctx, timeout

    def _call(self, system: str, prompt: str, schema) -> tuple[str, dict]:
        body = {
            "model": self.model, "stream": False, "format": schema.model_json_schema(),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx},
            "keep_alive": "30m",
        }
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.URLError as e:
            raise RuntimeError(f"Không gọi được Ollama ở {self.url} (đã chạy `ollama serve`?): {e}") from e
        return out.get("message", {}).get("content", ""), {
            "latency": round(time.perf_counter() - t, 3),
            "in_tokens": out.get("prompt_eval_count", 0) or 0,
            "out_tokens": out.get("eval_count", 0) or 0,
        }

    def generate(self, system: str, prompt: str, schema) -> tuple[dict, dict]:
        key = make_key(self.model, system, prompt, json.dumps(schema.model_json_schema(), sort_keys=True))
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached:
            if self.cache_only:
                raise LookupError("chưa có trong cache (cache_only)")
            raw, meta = self._call(system, prompt, schema)
            hit = {"raw": raw, "meta": meta}
            self.cache.set(key, hit)
        try:
            data = json.loads(hit["raw"])
        except json.JSONDecodeError:
            from app.baselines.vlm import parse_json_block
            data = parse_json_block(hit["raw"])
        meta = {**hit["meta"], "cached": cached, "model": self.model}
        log_generation(self.cache.namespace, self.model, [system, prompt], data, meta)
        return data, meta
