"""Client Gemini dùng chung (Analyst, LLM-as-judge): structured output + cache + chờ khi API quá tải.

    from app.llm.gemini import GeminiJSON
    llm = GeminiJSON(namespace="analyst")
    data, meta = llm.generate(system, prompt, ResponseModel)

Cache theo hash(model + system + prompt + schema) trong .cache/<namespace>/ -> chạy lại eval không tốn quota.
cache_only=True: không gọi API (thiếu cache thì LookupError) — dùng để kiểm tra phần nào còn thiếu.
"""
from __future__ import annotations

import json
import os
import threading
import time

from dotenv import dotenv_values

from app.baselines.llm import DEFAULT_MODEL, _api_key
from app.cache import ROOT, JsonCache, make_key
from app.tracing import log_generation


def model_from_env(var: str) -> str:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    return env.get(var) or env.get("GEMINI_MODEL") or DEFAULT_MODEL


class GeminiJSON:
    def __init__(self, namespace: str, model: str | None = None, model_env: str = "GEMINI_MODEL",
                 max_retries: int = 8, cache_only: bool = False):
        self.model = model or model_from_env(model_env)
        self.cache = JsonCache(namespace)
        self.max_retries, self.cache_only = max_retries, cache_only
        self._client, self._lock = None, threading.Lock()

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                from google import genai
                self._client = genai.Client(api_key=_api_key())
            return self._client

    def _call(self, system: str, prompt: str, schema) -> tuple[str, dict]:
        from google.genai import errors, types
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                          response_mime_type="application/json", response_schema=schema)
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                t = time.perf_counter()
                r = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                um = r.usage_metadata
                return r.text or "", {
                    "latency": round(time.perf_counter() - t, 3),
                    "in_tokens": getattr(um, "prompt_token_count", 0) or 0,
                    "out_tokens": (getattr(um, "candidates_token_count", 0) or 0)
                    + (getattr(um, "thoughts_token_count", 0) or 0)}
            except errors.APIError as e:
                # 429 do hết quota NGÀY thì chờ cũng vô ích -> báo luôn
                if e.code == 429 and "per day" in str(e):
                    raise
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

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
            data = {"_parse_error": hit["raw"][:500]}
        meta = {**hit["meta"], "cached": cached, "model": self.model}
        log_generation(self.cache.namespace, self.model, [system, prompt], data, meta)
        return data, meta
