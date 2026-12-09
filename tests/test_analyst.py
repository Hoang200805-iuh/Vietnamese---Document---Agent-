"""Analyst agent với LLM / tool giả + bộ chấm Q&A theo luật."""
from datetime import date

from app.agents.analyst import build_analyst
from app.db.sql_tool import UnsafeSQL
from eval.qa import date_in, mentioned, numbers_in, score_answer

MERCHANTS = ["Minimart Ngã Tư", "Mart Xanh Phú Mỹ", "Siêu Thị Mini An Phú", "Cà Phê Muối Bà Tư"]


class FakeLLM:
    def __init__(self, plans, answer):
        self.plans, self.answer, self.prompts = list(plans), answer, []

    def generate(self, system, prompt, schema):
        self.prompts.append(prompt)
        data = self.plans.pop(0) if schema.__name__ == "Plan" else self.answer
        return data, {"in_tokens": 10, "out_tokens": 5, "latency": 0.5}


class FakeSQL:
    def __init__(self, fail_first=False):
        self.calls, self.fail_first = [], fail_first

    def run(self, sql):
        self.calls.append(sql)
        if self.fail_first and len(self.calls) == 1:
            raise UnsafeSQL("Bảng 'pg_user' không được phép")
        return {"sql": sql, "columns": ["s", "receipt_ids"], "rows": [[150000, [3, 7]]], "truncated": False}


class FakeIndex:
    def search(self, q, k, mode):
        return [{"receipt_id": 9, "source_id": "synth_0009", "text": "Hoá đơn Minimart Ngã Tư. Các món: Bia lon."}]


def run(plans, answer, sql=None):
    llm = FakeLLM(plans, answer)
    sql = sql or FakeSQL()
    g = build_analyst(llm=llm, sql_tool=sql, index=FakeIndex(), today=date(2026, 12, 8))
    return g.invoke({"question": "Tháng 11 tôi chi bao nhiêu?"}), llm, sql


def test_sql_route_and_citations_filtered():
    out, llm, sql = run([{"tool": "sql", "sql": "SELECT 1"}],
                        {"answer": "150.000 đồng", "citations": [3, 7, 99]})
    assert out["route"] == "sql" and out["citations"] == [3, 7]          # id 99 bịa -> bị loại
    assert out["llm_calls"] == 2 and out["tokens"]["llm_seconds"] == 1.0


def test_sql_error_goes_back_to_plan_with_message():
    out, llm, sql = run([{"tool": "sql", "sql": "SELECT * FROM pg_user"}, {"tool": "sql", "sql": "SELECT 2"}],
                        {"answer": "ok", "citations": []}, FakeSQL(fail_first=True))
    assert len(sql.calls) == 2 and "pg_user" in llm.prompts[1] and out["llm_calls"] == 3


def test_retrieval_route():
    out, _, sql = run([{"tool": "retrieval", "search_query": "bia rượu"}],
                      {"answer": "Minimart Ngã Tư", "citations": [9]})
    assert out["route"] == "retrieval" and out["citations"] == [9] and sql.calls == []


def test_numbers_and_dates():
    assert numbers_in("Bạn đã chi 1.250.000 đồng (1,250,000)") == {1250000}
    assert 17 in numbers_in("Bạn đã ăn 17 lần")
    assert date_in("vào ngày 07/11/2026", "2026-11-07") and date_in("ngày 7 tháng 11", "2026-11-07")
    assert not date_in("ngày 17/11/2026", "2026-11-07")


def test_mentioned_whole_names_only():
    assert mentioned("Bạn mua ở Minimart Ngã Tư", MERCHANTS) == {"Minimart Ngã Tư"}
    assert mentioned("mart xanh phu my và SIÊU THỊ MINI AN PHÚ", MERCHANTS) == {"Mart Xanh Phú Mỹ", "Siêu Thị Mini An Phú"}


def test_score_answer_types():
    q = {"answer": ["Minimart Ngã Tư", "Mart Xanh Phú Mỹ"], "answer_type": "set"}
    assert score_answer(q, "Ở Minimart Ngã Tư và Mart Xanh Phú Mỹ.", MERCHANTS)
    assert not score_answer(q, "Ở Minimart Ngã Tư.", MERCHANTS)                                  # thiếu
    assert not score_answer(q, "Minimart Ngã Tư, Mart Xanh Phú Mỹ, Cà Phê Muối Bà Tư", MERCHANTS)  # thừa
    assert score_answer({"answer": "e_wallet", "answer_type": "text"}, "Bạn trả bằng ví điện tử.", MERCHANTS)
    assert score_answer({"answer": 11, "answer_type": "month"}, "Tháng 11 chi nhiều nhất", MERCHANTS)
    assert score_answer({"answer": 20223500, "answer_type": "number"}, "20.223.500 đồng", MERCHANTS)


def test_date_only_given_when_question_mentions_time():
    from app.agents.analyst import _mentions_time
    assert not _mentions_time("Tôi đã mua những món gì ở Mây Trắng?")
    assert not _mentions_time("Cửa hàng nào tôi chi nhiều nhất?")
    assert _mentions_time("Hôm nay tôi chi bao nhiêu?")
    assert _mentions_time("Chi tiêu tháng 3 năm 2025")


def test_sql_money_values_are_preformatted():
    from app.agents.analyst import _fmt_result
    out = _fmt_result("sql", {"sql": "x", "columns": ["merchant", "total_spent", "receipt_id", "year"],
                              "rows": [["Mart", 1234100, 4, 2025]], "truncated": False})
    assert '"1.234.100"' in out and "2025" in out and '"2.025"' not in out and ", 4," in out
