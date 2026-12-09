"""Chọn LLM theo cấu hình: LLM_PROVIDER=gemini (mặc định) | ollama. Hai client cùng interface
.generate(system, prompt, schema) -> (dict, meta), nên đổi model không phải sửa agent.

    from app.llm import make_llm
    llm = make_llm("analyst", model_env="ANALYST_MODEL")       # Gemini
    llm = make_llm("analyst", provider="ollama")               # Qwen2.5-7B local (OLLAMA_MODEL)
"""
from __future__ import annotations

import os

PROVIDERS = ("gemini", "ollama")


def provider_from_env() -> str:
    from dotenv import dotenv_values

    from app.cache import ROOT
    return ({**dotenv_values(ROOT / ".env"), **os.environ}.get("LLM_PROVIDER") or "gemini").lower()


def make_llm(namespace: str, provider: str | None = None, model_env: str = "GEMINI_MODEL",
             cache_only: bool = False):
    provider = (provider or provider_from_env()).lower()
    if provider == "gemini":
        from app.llm.gemini import GeminiJSON
        return GeminiJSON(namespace=namespace, model_env=model_env, cache_only=cache_only)
    if provider == "ollama":
        from app.llm.ollama import OllamaJSON
        # namespace cache riêng: không trộn với cache của Gemini
        return OllamaJSON(namespace=f"{namespace}_ollama", cache_only=cache_only)
    raise ValueError(f"LLM_PROVIDER phải là một trong {PROVIDERS}, nhận {provider!r}")
