"""Tracing Langfuse cho từng request: mỗi node LangGraph là 1 span, mỗi lời gọi LLM là 1 generation
(model, token vào/ra, chi phí USD, latency thật, có lấy từ cache không).

    from app.tracing import node_span, log_generation, trace_request
    with trace_request("extract", input={...}) as tr: ...          # 1 trace / request
    with node_span("ocr"): ...                                      # span lồng trong trace hiện tại
    log_generation("extract", model, prompt, raw, meta)             # sau mỗi lời gọi LLM

Tắt êm: thiếu LANGFUSE_PUBLIC_KEY/SECRET_KEY, LANGFUSE_ENABLED=0, hoặc server không chạy -> mọi hàm
là no-op, agent vẫn chạy bình thường (CI, unit test không cần Langfuse).
"""
from __future__ import annotations

import contextlib
import os
import threading

from dotenv import dotenv_values

from app.cache import ROOT

# USD / 1 triệu token (bảng giá Gemini 3.5 flash-lite đã dùng ở tuần 2). Model tự host: 0 (chỉ tốn điện/GPU).
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50)}

_CLIENT = None
_LOCK = threading.Lock()
_DISABLED = object()


def cost_usd(model: str, in_tokens: int, out_tokens: int) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return round((in_tokens * p_in + out_tokens * p_out) / 1e6, 8)


def client():
    """Client Langfuse dùng chung, hoặc None nếu tracing tắt."""
    global _CLIENT
    with _LOCK:
        if _CLIENT is None:
            env = {**dotenv_values(ROOT / ".env"), **os.environ}
            pk, sk = env.get("LANGFUSE_PUBLIC_KEY", ""), env.get("LANGFUSE_SECRET_KEY", "")
            if env.get("LANGFUSE_ENABLED", "1") == "0" or not pk or not sk or "change-me" in pk:
                _CLIENT = _DISABLED
            else:
                try:
                    from langfuse import Langfuse
                    lf = Langfuse(public_key=pk, secret_key=sk, host=env.get("LANGFUSE_HOST", "http://localhost:3000"))
                    _CLIENT = lf if lf.auth_check() else _DISABLED
                except Exception:  # noqa: BLE001 — server tắt / chưa cài SDK: chạy không tracing
                    _CLIENT = _DISABLED
        return None if _CLIENT is _DISABLED else _CLIENT


def enabled() -> bool:
    return client() is not None


@contextlib.contextmanager
def trace_request(name: str, input=None, metadata: dict | None = None, user_id: str | None = None):
    """Span gốc của 1 request (1 ảnh upload, 1 câu hỏi). Trả về span (hoặc None) để .update(output=...)."""
    lf = client()
    if lf is None:
        yield None
        return
    with lf.start_as_current_span(name=name, input=input, metadata=metadata) as sp:
        lf.update_current_trace(name=name, user_id=user_id, input=input, metadata=metadata)
        yield sp


@contextlib.contextmanager
def node_span(name: str, input=None):
    lf = client()
    if lf is None:
        yield None
        return
    with lf.start_as_current_span(name=name, input=input) as sp:
        yield sp


def log_generation(name: str, model: str, prompt, output, meta: dict) -> None:
    """Ghi 1 lời gọi LLM. latency trong meta là thời gian gọi THẬT (cả khi kết quả lấy từ cache)."""
    lf = client()
    if lf is None:
        return
    tin, tout = meta.get("in_tokens", 0) or 0, meta.get("out_tokens", 0) or 0
    with lf.start_as_current_generation(name=name, model=model, input=prompt) as g:
        g.update(output=output, usage_details={"input": tin, "output": tout},
                 cost_details={"total": cost_usd(model, tin, tout)},
                 metadata={"latency_s": meta.get("latency"), "cached": meta.get("cached", False)})


def traced(name: str, fn):
    """Bọc 1 node LangGraph: (state) -> dict thành span cùng tên (output = các khoá node cập nhật)."""
    def wrapper(state):
        with node_span(name) as sp:
            out = fn(state)
            if sp is not None:
                sp.update(output={k: v for k, v in (out or {}).items() if k not in ("ocr_text",)})
            return out
    wrapper.__name__ = getattr(fn, "__name__", name)
    return wrapper


def flush() -> None:
    lf = client()
    if lf is not None:
        lf.flush()
