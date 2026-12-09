"""Analyst agent (LangGraph): câu hỏi tiếng Việt -> router chọn tool -> SQL hoặc retrieval -> trả lời có trích dẫn.

    plan --(sql)--------> run_sql --(lỗi/bị chặn, còn lượt)--> plan
       └-(retrieval)----> retrieve
    run_sql / retrieve --> answer -> END

    from app.agents.analyst import build_analyst
    graph = build_analyst(schema="public")
    out = graph.invoke({"question": "Tháng 11 tôi chi bao nhiêu cho ăn uống?"})
    out["answer"], out["citations"], out["route"]

- plan (1 lời gọi LLM): router + viết luôn SQL hoặc câu truy vấn tìm kiếm -> ít lời gọi hơn tách 2 bước.
  SQL cho câu tính toán/lọc chính xác (tổng, đếm, lớn nhất, theo ngày/tháng/cửa hàng/hình thức thanh toán);
  retrieval cho câu hỏi theo NGHĨA ("đồ uống có cồn", "đồ vệ sinh cá nhân") không khớp chữ với tên món.
- run_sql: tool SQL an toàn (app/db/sql_tool.py). Bị chặn hoặc lỗi -> quay lại plan kèm thông báo lỗi.
- answer (1 lời gọi LLM): chỉ dựa trên kết quả tool; trích dẫn = id hoá đơn CÓ trong kết quả (id bịa bị loại).
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.db.sql_tool import SCHEMA_PROMPT
from app.tracing import traced

MAX_SQL_TRIES = 3
RETRIEVE_K = 15

PLAN_SYSTEM = """Bạn là bộ định tuyến của trợ lý chi tiêu. Dữ liệu là các hoá đơn người dùng đã lưu trong PostgreSQL.
Chọn đúng 1 công cụ:
- "sql": câu hỏi cần TÍNH TOÁN hoặc LỌC CHÍNH XÁC theo cửa hàng, ngày, tháng, danh mục, hình thức thanh toán,
  số tiền, hoặc tên món có trong câu hỏi (tổng, đếm, trung bình, lớn nhất, hoá đơn ngày X ở Y...).
  Khi đó viết 1 câu SELECT PostgreSQL chạy trên schema dưới đây.
- "retrieval": câu hỏi theo NGHĨA / nhóm hàng chung chung mà tên món trên hoá đơn có thể không chứa đúng chữ
  trong câu hỏi (vd "đồ uống có cồn" -> bia, rượu; "đồ dùng vệ sinh cá nhân" -> kem đánh răng, dầu gội).
  Khi đó viết search_query: mô tả ngắn các món/loại hàng cần tìm (có thể liệt kê ví dụ tên món).

Schema:
{schema}

Quy tắc viết SQL:
- Chỉ SELECT trên 2 bảng receipts, receipt_items. Không chỉ định schema.
- So khớp tên cửa hàng / món bằng ILIKE '%...%' (không phân biệt hoa thường), vì tên có thể khác chút ít.
- Luôn trả kèm id hoá đơn để trích dẫn: với câu tổng hợp dùng array_agg(DISTINCT r.id) AS receipt_ids.
- CHỈ lọc theo ngày/tháng/năm khi câu hỏi CÓ nhắc thời gian (hôm nay, tuần này, tháng 11, năm 2025...).
  Câu hỏi không nhắc thời gian ("tổng cộng", "tất cả", "nhiều nhất") = tính trên TẤT CẢ hoá đơn, không WHERE theo ngày.
- Năm không nói rõ thì hiểu là năm của dữ liệu (xem "Hôm nay").
- Tiền là số nguyên VND."""

ANSWER_SYSTEM = """Bạn là trợ lý chi tiêu cá nhân, trả lời bằng tiếng Việt, ngắn gọn (1–3 câu).
- CHỈ dùng dữ liệu trong phần "Kết quả công cụ". Không đủ dữ liệu thì nói rõ là không tìm thấy.
- Số tiền ghi đầy đủ chữ số, có dấu chấm phân cách hàng nghìn và chữ "đồng" (vd 1.250.000 đồng).
- Ngày ghi dạng dd/mm/yyyy. Hình thức thanh toán ghi bằng tiếng Việt (tiền mặt, thẻ, chuyển khoản, ví điện tử).
- Câu hỏi "ở đâu / những nơi nào" thì liệt kê đủ tên các cửa hàng phù hợp (mỗi tên 1 lần).
- Với kết quả tìm kiếm (retrieval): chỉ tính những hoá đơn THỰC SỰ có món phù hợp câu hỏi; bỏ qua hoá đơn không liên quan.
- citations: danh sách id hoá đơn (số nguyên) đã dùng để trả lời, lấy từ kết quả công cụ."""


class Plan(BaseModel):
    tool: Literal["sql", "retrieval"]
    sql: str | None = Field(default=None, description="câu SELECT nếu tool = sql")
    search_query: str | None = Field(default=None, description="truy vấn tìm kiếm nếu tool = retrieval")


class Answer(BaseModel):
    answer: str
    citations: list[int] = Field(default_factory=list)


class AnalystState(TypedDict, total=False):
    question: str
    route: str                      # sql | retrieval
    sql: str | None
    search_query: str | None
    tool_result: Any                # kết quả SQL (dict) hoặc danh sách hoá đơn tìm được
    sql_errors: list[str]           # lỗi của các lần thử SQL trước (đưa lại cho plan)
    answer: str
    citations: list[int]
    llm_calls: int
    tokens: dict                    # in, out, llm_seconds (thời gian gọi LLM thật, lấy từ cache nếu có)


def _ids_in(result: Any) -> set[int]:
    """Mọi id hoá đơn xuất hiện trong kết quả tool (cột id / receipt_id / receipt_ids hoặc payload tìm kiếm)."""
    ids: set[int] = set()
    if isinstance(result, list):
        return {h["receipt_id"] for h in result}
    if isinstance(result, dict) and result.get("rows") is not None:
        for c, col in enumerate(result["columns"]):
            if col in ("id", "receipt_id", "receipt_ids"):
                for row in result["rows"]:
                    v = row[c]
                    for x in (v if isinstance(v, list) else [v]):
                        if isinstance(x, int):
                            ids.add(x)
    return ids


def _fmt_result(route: str, result: Any) -> str:
    if route == "retrieval":
        return "\n".join(f"[id {h['receipt_id']}] {h['text']}" for h in result) or "(không có hoá đơn nào)"
    if isinstance(result, dict) and "error" in result:
        return f"Lỗi: {result['error']}"
    rows = [[_money_str(col, v) for col, v in zip(result["columns"], row)] for row in result["rows"]]
    return json.dumps({"sql": result["sql"], "columns": result["columns"], "rows": rows,
                       "truncated": result["truncated"]}, ensure_ascii=False, default=str)


_TIME_RE = re.compile(r"hôm|tuần|tháng|năm|ngày|nay|qua\b|gần đây|vừa|mới|sáng|chiều|tối|cuối|đầu|"
                      r"\d{1,2}/\d{1,4}|\b(19|20)\d{2}\b", re.IGNORECASE)


def _mentions_time(question: str) -> bool:
    return bool(_TIME_RE.search(question or ""))


_NOT_MONEY = ("id", "year", "month", "day", "count", "nam", "thang", "ngay", "so_", "qty", "sl")


def _money_str(col: str, v: Any) -> Any:
    """Số tiền -> chuỗi đã định dạng "1.234.100" (model nhỏ hay tự định dạng sai: 1.234.100 -> 1.234.000)."""
    from decimal import Decimal
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)) or abs(v) < 1000 \
            or any(k in col.lower() for k in _NOT_MONEY):
        return v
    return f"{int(round(v)):,}".replace(",", ".")


def build_analyst(llm=None, sql_tool=None, index=None, schema: str = "public", today: date | None = None,
                  retrieve_mode: str = "hybrid", force_route: str | None = None):
    """llm: có .generate(system, prompt, schema) -> (dict, meta). sql_tool: có .run(sql) -> dict.
    index: có .search(q, k, mode) -> list[dict]. force_route: 'sql' | 'retrieval' để ablation router."""
    if llm is None:
        from app.llm import make_llm
        llm = make_llm("analyst", model_env="ANALYST_MODEL")       # LLM_PROVIDER: gemini | ollama
    if sql_tool is None:
        from app.db.sql_tool import SQLTool
        sql_tool = SQLTool(schema)
    if index is None:
        from app.agents.retriever import ReceiptIndex
        index = ReceiptIndex(schema)
    today = today or date.today()
    plan_system = PLAN_SYSTEM.format(schema=SCHEMA_PROMPT)

    def _count(s, meta):
        tok = dict(s.get("tokens") or {"in": 0, "out": 0, "llm_seconds": 0.0})
        tok["in"] += meta.get("in_tokens", 0)
        tok["out"] += meta.get("out_tokens", 0)
        tok["llm_seconds"] = round(tok["llm_seconds"] + meta.get("latency", 0.0), 3)
        return {"llm_calls": (s.get("llm_calls") or 0) + 1, "tokens": tok}

    def node_plan(s: AnalystState) -> dict:
        # câu hỏi trước, ngày hiện tại sau + nói rõ chỉ dùng cho mốc thời gian tương đối: model nhỏ (Qwen-7B)
        # thấy "Hôm nay: ..." đứng đầu là tự thêm WHERE receipt_date = hôm nay vào mọi câu
        # Chỉ đưa ngày hiện tại khi câu hỏi có nhắc thời gian: có ngày trong prompt là Qwen lọc theo ngày bất kể câu hỏi
        prompt = f"Câu hỏi: {s['question']}"
        if _mentions_time(s["question"]):
            prompt += f"\n(Ngày hiện tại: {today.isoformat()})"
        else:
            prompt += "\n(Câu hỏi không nhắc thời gian: KHÔNG lọc theo ngày.)"
        if force_route:
            prompt += f"\nBắt buộc dùng công cụ: {force_route}"
        if s.get("sql_errors"):
            prompt += ("\n\nCác câu SQL trước bị lỗi, hãy viết lại:\n"
                       + "\n".join(f"- {e}" for e in s["sql_errors"]))
        data, meta = llm.generate(plan_system, prompt, Plan)
        route = force_route or data.get("tool") or "retrieval"
        return {"route": route, "sql": data.get("sql"), "search_query": data.get("search_query"), **_count(s, meta)}

    def node_run_sql(s: AnalystState) -> dict:
        from app.db.sql_tool import UnsafeSQL
        try:
            if not s.get("sql"):
                raise UnsafeSQL("Thiếu câu SQL.")
            return {"tool_result": sql_tool.run(s["sql"])}
        except Exception as e:  # noqa: BLE001 — UnsafeSQL hoặc lỗi DB: trả về cho plan viết lại
            msg = f"{s.get('sql')!r}: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            return {"tool_result": {"error": msg}, "sql_errors": (s.get("sql_errors") or []) + [msg]}

    def after_sql(s: AnalystState) -> str:
        failed = isinstance(s["tool_result"], dict) and "error" in s["tool_result"]
        return "plan" if failed and len(s.get("sql_errors") or []) < MAX_SQL_TRIES else "answer"

    def node_retrieve(s: AnalystState) -> dict:
        q = s.get("search_query") or s["question"]
        return {"tool_result": index.search(q, k=RETRIEVE_K, mode=retrieve_mode)}

    def node_answer(s: AnalystState) -> dict:
        # như node_plan: chỉ đưa ngày khi câu hỏi nhắc thời gian, tránh model nhỏ tự thêm "hôm nay" vào câu trả lời
        prompt = (f"Câu hỏi: {s['question']}\n\n"
                  f"Kết quả công cụ ({s['route']}):\n{_fmt_result(s['route'], s['tool_result'])}\n\n"
                  "(Số tiền trong kết quả đã định dạng sẵn: chép nguyên văn, thêm 'đồng'.)")
        if _mentions_time(s["question"]):
            prompt += f"\n(Ngày hiện tại: {today.isoformat()})"
        data, meta = llm.generate(ANSWER_SYSTEM, prompt, Answer)
        allowed = _ids_in(s["tool_result"])
        cites = [c for c in data.get("citations") or [] if c in allowed]
        return {"answer": data.get("answer", ""), "citations": sorted(set(cites)), **_count(s, meta)}

    def route(s: AnalystState) -> str:
        return "run_sql" if s["route"] == "sql" else "retrieve"

    g = StateGraph(AnalystState)
    for name, fn in [("plan", node_plan), ("run_sql", node_run_sql), ("retrieve", node_retrieve),
                     ("answer", node_answer)]:
        g.add_node(name, traced(name, fn))
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, {"run_sql": "run_sql", "retrieve": "retrieve"})
    g.add_conditional_edges("run_sql", after_sql, {"plan": "plan", "answer": "answer"})
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", END)
    return g.compile()
