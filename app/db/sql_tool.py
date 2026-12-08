"""Tool SQL an toàn cho Analyst agent: model viết SELECT, tool kiểm tra rồi chạy bằng user CHỈ ĐỌC.

    from app.db.sql_tool import SQLTool
    tool = SQLTool(schema="qa_agent")
    tool.run("SELECT sum(total) FROM receipts WHERE category = 'food_and_drink'")
    # -> {"columns": [...], "rows": [[...]], "truncated": False, "sql": "<câu đã chạy>"}

Hai lớp bảo vệ (lớp này hỏng thì lớp kia vẫn chặn):
1. Ứng dụng (validate_sql, dùng sqlglot): đúng 1 câu lệnh; chỉ SELECT (kể cả WITH/UNION);
   chỉ bảng trong whitelist (receipts, receipt_items) + CTE tự đặt; không chỉ định schema khác;
   chặn hàm hệ thống (pg_*, dblink, lo_*, set_config...); tự thêm LIMIT.
2. Database: user `docai_ro` chỉ có quyền SELECT trên 2 bảng của các schema được cấp,
   default_transaction_read_only = on, statement_timeout = 3 s (ensure_readonly_role tạo/cập nhật).
"""
from __future__ import annotations

import datetime as dt
import decimal
import os
import secrets

import sqlglot
from dotenv import dotenv_values
from sqlglot import exp

from app.cache import ROOT
from app.db.store import check_schema_name, dsn

ALLOWED_TABLES = {"receipts", "receipt_items"}
DENY_FUNCS = {"set_config", "current_setting", "dblink", "dblink_exec", "query_to_xml", "copy",
              "lo_import", "lo_export", "lo_get", "lo_put", "version", "inet_server_addr"}
MAX_ROWS = 200
TIMEOUT_MS = 3000
RO_USER = "docai_ro"

SCHEMA_PROMPT = """Bảng receipts (mỗi dòng 1 hoá đơn):
  id INT (mã hoá đơn — dùng để trích dẫn), merchant TEXT (tên cửa hàng), receipt_date DATE,
  subtotal BIGINT, discount BIGINT (số tiền được giảm, >= 0), total BIGINT (số tiền đã trả, VND),
  payment_method TEXT ('cash' | 'card' | 'bank_transfer' | 'e_wallet' | NULL nếu hoá đơn không ghi),
  category TEXT ('food_and_drink' = ăn uống | 'groceries' = siêu thị/tạp hoá/chợ | 'shopping' | 'other')
Bảng receipt_items (mỗi dòng 1 món):
  receipt_id INT (-> receipts.id), line_no INT, name TEXT (tên món như in trên hoá đơn),
  qty NUMERIC, unit_price BIGINT (có thể NULL), line_total BIGINT (thành tiền của dòng)"""


class UnsafeSQL(ValueError):
    pass


def _func_name(f: exp.Func) -> str:
    return (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()


def validate_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Trả về câu SQL đã chuẩn hoá (có LIMIT) hoặc raise UnsafeSQL kèm lý do (đưa lại cho model sửa)."""
    try:
        stmts = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"SQL không hợp lệ: {str(e).splitlines()[0]}") from e
    if len(stmts) != 1:
        raise UnsafeSQL("Chỉ được chạy đúng 1 câu lệnh.")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQL(f"Chỉ cho phép SELECT (nhận được {tree.key.upper()}).")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter,
                             exp.Command, exp.Copy, exp.Merge, exp.Into, exp.Lock)):
            raise UnsafeSQL(f"Không cho phép {node.key.upper()}.")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if t.args.get("db") or t.args.get("catalog"):
            raise UnsafeSQL(f"Không được chỉ định schema/database ({t.sql()}).")
        if name not in ALLOWED_TABLES and name not in ctes:
            raise UnsafeSQL(f"Bảng {name!r} không được phép; chỉ dùng: {', '.join(sorted(ALLOWED_TABLES))}.")
    for f in tree.find_all(exp.Func):
        n = _func_name(f)
        if n.startswith(("pg_", "lo_")) or n in DENY_FUNCS:
            raise UnsafeSQL(f"Hàm {n}() không được phép.")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(max_rows)
    return tree.sql(dialect="postgres")


def _jsonable(v):
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


def _env() -> dict:
    return {**dotenv_values(ROOT / ".env"), **os.environ}


def ro_password(create: bool = False) -> str:
    """Mật khẩu user chỉ đọc lấy từ .env (POSTGRES_RO_PASSWORD); chưa có thì sinh và ghi thêm vào .env."""
    pw = _env().get("POSTGRES_RO_PASSWORD")
    if not pw and create:
        pw = secrets.token_urlsafe(18)
        with open(ROOT / ".env", "a", encoding="utf-8") as f:
            f.write(f"\n# user Postgres chỉ đọc cho tool SQL của Analyst (scripts/build_qa_db.py tạo)\n"
                    f"POSTGRES_RO_PASSWORD={pw}\n")
    if not pw:
        raise SystemExit("Thiếu POSTGRES_RO_PASSWORD — chạy scripts/build_qa_db.py trước")
    return pw


def ensure_readonly_role(admin_conn, schemas: list[str]) -> None:
    """Tạo/cập nhật user docai_ro: chỉ SELECT trên receipts + receipt_items của các schema cho trước."""
    from psycopg import sql
    pw = ro_password(create=True)
    db = admin_conn.info.dbname
    with admin_conn.transaction():
        exists = admin_conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (RO_USER,)).fetchone()
        verb = "ALTER" if exists else "CREATE"
        admin_conn.execute(sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(RO_USER), sql.Literal(pw)))
        admin_conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(sql.Identifier(RO_USER)))
        admin_conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = {}").format(
            sql.Identifier(RO_USER), sql.Literal(f"{TIMEOUT_MS}ms")))
        admin_conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), sql.Identifier(RO_USER)))
        for s in schemas:
            s = check_schema_name(s)
            admin_conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(sql.Identifier(s), sql.Identifier(RO_USER)))
            admin_conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {}").format(
                sql.Identifier(s), sql.Identifier(RO_USER)))
            for t in sorted(ALLOWED_TABLES):
                admin_conn.execute(sql.SQL("GRANT SELECT ON {}.{} TO {}").format(
                    sql.Identifier(s), sql.Identifier(t), sql.Identifier(RO_USER)))


class SQLTool:
    def __init__(self, schema: str = "public"):
        import psycopg
        from psycopg.conninfo import make_conninfo
        self.schema = check_schema_name(schema)
        # thay user/password admin bằng user chỉ đọc; ép read-only + timeout ngay cả khi role bị cấu hình sai
        conninfo = make_conninfo(dsn(), user=RO_USER, password=ro_password())
        self.conn = psycopg.connect(conninfo, autocommit=True, options=(
            f"-c search_path={self.schema} -c default_transaction_read_only=on -c statement_timeout={TIMEOUT_MS}"))

    def run(self, sql_text: str) -> dict:
        safe = validate_sql(sql_text)
        cur = self.conn.execute(safe)
        cols = [d.name for d in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
        return {"sql": safe, "columns": cols, "rows": [[_jsonable(v) for v in r] for r in rows[:MAX_ROWS]],
                "truncated": len(rows) > MAX_ROWS}

    def close(self) -> None:
        self.conn.close()
