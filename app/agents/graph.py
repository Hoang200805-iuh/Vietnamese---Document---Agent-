"""Extractor agent trên LangGraph: ảnh hoá đơn -> Receipt đã kiểm tra -> (tuỳ chọn) lưu Postgres.

    ocr -> extract -> validate --(có lỗi, còn lượt)--> extract   (tối đa max_retries lần thử lại)
                          └--(hết lỗi / hết lượt)--> finalize -> classify -> save -> END

    from app.agents.graph import build_extractor
    graph = build_extractor()                     # OCR + Gemini (ảnh + OCR), 2 lần thử lại, không lưu DB
    out = graph.invoke({"image_path": "data/synth/images/synth_0001.jpg"})
    out["receipt"], out["needs_review"], out["attempts"]

- validate: Pydantic (đúng kiểu) + Receipt.consistency_errors() (Σ dòng, subtotal − giảm giá = total...).
  Lỗi được đưa nguyên văn vào prompt của lần thử sau.
- finalize: chọn lần thử ÍT lỗi nhất (hoà thì lấy lần sớm hơn). Vẫn còn lỗi sau mọi lần thử ->
  needs_review = True (cần người kiểm tra), KHÔNG tự sửa số cho khớp.
- Mọi thành phần ngoài (OCR, model, DB) truyền vào build_extractor -> test được bằng bản giả.
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.agents.category import classify
from app.agents.repair import repair_items
from app.baselines.vlm import coerce_receipt
from app.schemas import Receipt
from app.tracing import traced

DEFAULT_MAX_RETRIES = 2


class Attempt(TypedDict, total=False):
    receipt: dict          # output đã làm sạch (coerce) của lần thử
    errors: list[str]      # lỗi validate của lần thử (rỗng = đạt)
    latency: float
    in_tokens: int
    out_tokens: int
    cached: bool


class ExtractState(TypedDict, total=False):
    image_path: str
    source_id: str | None          # id trong bộ dữ liệu (nếu có), lưu kèm vào DB
    ocr_text: str
    ocr_seconds: float
    attempts: Annotated[list[Attempt], operator.add]   # mỗi node extract nối thêm 1 phần tử
    receipt: dict                  # kết quả cuối (đã chuẩn hoá theo Receipt nếu hợp lệ)
    errors: list[str]              # lỗi còn lại của kết quả cuối
    needs_review: bool
    category_source: str           # model | keywords | default
    db_id: int | None


def validate_receipt(pred: dict) -> tuple[dict, list[str]]:
    """-> (dict đã làm sạch / chuẩn hoá, danh sách lỗi bằng tiếng Việt)."""
    if "_parse_error" in pred:
        return pred, ["Output không phải JSON hợp lệ."]
    errors: list[str] = []
    try:
        Receipt.model_validate(pred)
    except ValidationError as e:
        for err in e.errors()[:5]:
            loc = ".".join(str(x) for x in err["loc"])
            errors.append(f"Trường {loc} sai định dạng: {err['msg']}.")
    clean, _ = coerce_receipt(pred)
    try:
        r = Receipt.model_validate(clean)
    except ValidationError:
        return clean, errors or ["Output sai schema."]
    return r.model_dump(mode="json"), errors + r.consistency_errors()


def build_extractor(extractor: Any = None, ocr: Any = None, store: Any = None,
                    max_retries: int = DEFAULT_MAX_RETRIES, on_event: Callable[[str, dict], None] | None = None,
                    repair: bool = True):
    """extractor: có .extract(image_path, ocr_text, feedback=None) -> (dict, meta) — mặc định theo LLM_PROVIDER
    (gemini: MultimodalExtractor; ollama: OllamaExtractor, model OLLAMA_EXTRACT_MODEL).
    ocr: có .run(path) -> kết quả có .text, .timings — mặc định OCREngine. store: có .save(state) -> id, hoặc None."""
    if extractor is None:
        from app.agents.extractor import make_extractor
        extractor = make_extractor()
    log = on_event or (lambda *_: None)

    def node_ocr(s: ExtractState) -> dict:
        if s.get("ocr_text") is not None:
            return {}
        nonlocal ocr
        if ocr is None:
            from app.ocr.engine import OCREngine
            ocr = OCREngine()
        t = time.perf_counter()
        r = ocr.run(s["image_path"])
        secs = r.timings.get("total", time.perf_counter() - t) if getattr(r, "timings", None) else time.perf_counter() - t
        return {"ocr_text": r.text, "ocr_seconds": round(secs, 3)}

    def node_extract(s: ExtractState) -> dict:
        prev = (s.get("attempts") or [])[-1:] or None
        feedback = (prev[0]["receipt"], prev[0]["errors"]) if prev else None
        pred, meta = extractor.extract(s["image_path"], s.get("ocr_text", ""), feedback=feedback)
        clean, errors = validate_receipt(pred)
        if repair and "_parse_error" not in clean:
            fixed, notes = repair_items(clean, s.get("ocr_text"))   # chỉ lấy số được in trên dòng OCR của món
            if notes:
                clean, errors = validate_receipt(fixed)
                log("repair", {"notes": notes})
        att: Attempt = {"receipt": clean, "errors": errors, "latency": meta.get("latency", 0.0),
                        "in_tokens": meta.get("in_tokens", 0), "out_tokens": meta.get("out_tokens", 0),
                        "cached": meta.get("cached", False)}
        log("attempt", {"n": len(s.get("attempts") or []) + 1, "errors": errors})
        return {"attempts": [att]}

    # validate chạy ngay trong extract (để lưu lỗi cùng lần thử); node riêng chỉ để rẽ nhánh rõ ràng trên đồ thị
    def node_validate(s: ExtractState) -> dict:
        return {"errors": s["attempts"][-1]["errors"]}

    def route(s: ExtractState) -> str:
        return "extract" if s["errors"] and len(s["attempts"]) <= max_retries else "finalize"

    def node_finalize(s: ExtractState) -> dict:
        best = min(range(len(s["attempts"])), key=lambda i: (len(s["attempts"][i]["errors"]), i))
        a = s["attempts"][best]
        return {"receipt": a["receipt"], "errors": a["errors"], "needs_review": bool(a["errors"])}

    def node_classify(s: ExtractState) -> dict:
        if "_parse_error" in s["receipt"]:
            return {"category_source": "none"}
        cat, src = classify(s["receipt"])
        return {"receipt": {**s["receipt"], "category": cat}, "category_source": src}

    def node_save(s: ExtractState) -> dict:
        return {"db_id": store.save(s)} if store is not None else {}

    g = StateGraph(ExtractState)
    for name, fn in [("ocr", node_ocr), ("extract", node_extract), ("validate", node_validate),
                     ("finalize", node_finalize), ("classify", node_classify), ("save", node_save)]:
        g.add_node(name, traced(name, fn))          # 1 span Langfuse / node (no-op nếu tắt)
    g.add_edge(START, "ocr")
    g.add_edge("ocr", "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", route, {"extract": "extract", "finalize": "finalize"})
    g.add_edge("finalize", "classify")
    g.add_edge("classify", "save")
    g.add_edge("save", END)
    return g.compile()
