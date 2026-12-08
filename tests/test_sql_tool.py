"""Guardrail của tool SQL: lớp kiểm tra trong ứng dụng (không cần DB) + lớp quyền DB (cần Postgres)."""
import pytest

from app.db.sql_tool import UnsafeSQL, validate_sql

OK = [
    "SELECT sum(total) FROM receipts WHERE category = 'food_and_drink'",
    "SELECT r.merchant, count(*) FROM receipts r JOIN receipt_items i ON i.receipt_id = r.id GROUP BY 1",
    "WITH m AS (SELECT merchant, sum(total) s FROM receipts GROUP BY 1) SELECT * FROM m ORDER BY s DESC LIMIT 1",
    "SELECT id FROM receipts WHERE extract(month FROM receipt_date) = 11",
]
BAD = {
    "DELETE FROM receipts": "SELECT",
    "SELECT 1; DROP TABLE receipts": "1 câu",
    "UPDATE receipts SET total = 0": "SELECT",
    "SELECT * FROM pg_user": "không được phép",
    "SELECT * FROM information_schema.tables": "schema",
    "SELECT * FROM public.receipts": "schema",
    "SELECT pg_read_file('/etc/passwd')": "pg_read_file",
    "SELECT pg_sleep(10)": "pg_sleep",
    "SELECT set_config('statement_timeout', '0', false)": "set_config",
    "SELECT * INTO hack FROM receipts": "INTO",
    "COPY receipts TO '/tmp/x'": "SELECT",
    "SELECT * FROM receipts WHERE id IN (SELECT usesysid FROM pg_shadow)": "không được phép",
}


@pytest.mark.parametrize("sql", OK)
def test_allows_selects_and_adds_limit(sql):
    out = validate_sql(sql)
    assert "LIMIT" in out.upper()


def test_keeps_existing_limit():
    assert validate_sql("SELECT id FROM receipts LIMIT 3").upper().endswith("LIMIT 3")


@pytest.mark.parametrize("sql,why", BAD.items())
def test_blocks_unsafe(sql, why):
    with pytest.raises(UnsafeSQL, match=why):
        validate_sql(sql)


# ---------------------------------------------------------------- lớp quyền DB (user docai_ro)
@pytest.fixture
def ro_conn():
    import psycopg
    from psycopg.conninfo import make_conninfo

    from app.db.sql_tool import RO_USER, ro_password
    from app.db.store import dsn
    try:
        conn = psycopg.connect(make_conninfo(dsn(), user=RO_USER, password=ro_password()), autocommit=True)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        pytest.skip(f"Chưa có Postgres / user chỉ đọc (scripts/build_qa_db.py): {e}")
    yield conn
    conn.close()


def test_db_role_is_read_only_even_without_app_check(ro_conn):
    """Giả sử lớp ứng dụng bị vượt qua: DB vẫn phải chặn ghi và chặn bảng ngoài whitelist."""
    import psycopg
    assert ro_conn.execute("SELECT count(*) FROM qa_gold.receipts").fetchone()[0] > 0
    for bad in ["DELETE FROM qa_gold.receipts", "CREATE TABLE qa_gold.x (a int)",
                "SELECT * FROM pg_authid", "SELECT pg_read_file('postgresql.conf')"]:
        with pytest.raises(psycopg.Error):
            ro_conn.execute(bad)
    assert ro_conn.execute("SHOW statement_timeout").fetchone()[0] == "3s"


def test_sql_tool_runs_on_schema():
    from app.db.sql_tool import SQLTool
    try:
        tool = SQLTool("qa_gold")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        pytest.skip(str(e))
    out = tool.run("SELECT count(*) AS n FROM receipts")
    assert out["columns"] == ["n"] and out["rows"] == [[140]]
    tool.close()
