"""Sinh file .env từ .env.example, thay mọi giá trị 'change-me' bằng bí mật ngẫu nhiên.

Dùng:  python scripts/init_env.py            (không ghi đè nếu .env đã tồn tại)
       python scripts/init_env.py --force    (ghi đè)
"""
from __future__ import annotations

import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="ghi đè .env đã có")
    args = parser.parse_args()

    src, dst = ROOT / ".env.example", ROOT / ".env"
    if dst.exists() and not args.force:
        print(f"{dst} đã tồn tại — bỏ qua (dùng --force để ghi đè).")
        return

    pg_password = secrets.token_urlsafe(18)
    values = {
        "POSTGRES_PASSWORD": pg_password,
        "LANGFUSE_PUBLIC_KEY": "pk-lf-" + secrets.token_hex(16),
        "LANGFUSE_SECRET_KEY": "sk-lf-" + secrets.token_hex(16),
        "LANGFUSE_NEXTAUTH_SECRET": secrets.token_urlsafe(32),
        "LANGFUSE_SALT": secrets.token_urlsafe(32),
        "LANGFUSE_ENCRYPTION_KEY": secrets.token_hex(32),
        "LANGFUSE_INIT_USER_PASSWORD": secrets.token_urlsafe(12),
        "CLICKHOUSE_PASSWORD": secrets.token_hex(16),
        "REDIS_PASSWORD": secrets.token_hex(16),
        "MINIO_PASSWORD": secrets.token_hex(16),
    }

    out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Z0-9_]+)=", line)
        if m and m.group(1) in values:
            line = f"{m.group(1)}={values[m.group(1)]}"
        elif m and m.group(1) == "DATABASE_URL":
            line = line.replace("change-me", pg_password)
        out.append(line)

    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Đã tạo {dst}")
    print(f"Đăng nhập Langfuse: admin@example.com / {values['LANGFUSE_INIT_USER_PASSWORD']}")


if __name__ == "__main__":
    main()
