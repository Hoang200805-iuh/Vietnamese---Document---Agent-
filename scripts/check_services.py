"""Kiểm tra 3 service hạ tầng (Postgres, Qdrant, Langfuse) đã sẵn sàng.

Dùng:  python scripts/check_services.py [--wait 120]
Chỉ dùng thư viện chuẩn để chạy được ngay cả trước khi cài requirements.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> dict[str, str]:
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    env.update({k: v for k, v in os.environ.items() if k in env})
    return env


def http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, r.read().decode("utf-8", "replace")


def check_postgres(env: dict[str, str]) -> str:
    port = int(env.get("POSTGRES_PORT", 5432))
    with socket.create_connection(("127.0.0.1", port), timeout=3):
        pass
    return f"cổng {port} mở"


def check_qdrant(env: dict[str, str]) -> str:
    url = env.get("QDRANT_URL", "http://localhost:6333")
    _, body = http_get(url)
    return "version " + json.loads(body).get("version", "?")


def check_langfuse(env: dict[str, str]) -> str:
    host = env.get("LANGFUSE_HOST", "http://localhost:3000")
    _, body = http_get(f"{host}/api/public/health")
    version = json.loads(body).get("version", "?")
    # xác thực API key đã được khởi tạo sẵn (LANGFUSE_INIT_*)
    token = base64.b64encode(
        f"{env['LANGFUSE_PUBLIC_KEY']}:{env['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()
    status, _ = http_get(f"{host}/api/public/projects", {"Authorization": f"Basic {token}"})
    return f"version {version}, API key hợp lệ (HTTP {status})"


CHECKS = {"postgres": check_postgres, "qdrant": check_qdrant, "langfuse": check_langfuse}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0, help="số giây tối đa chờ service lên")
    args = parser.parse_args()
    env = load_env()

    deadline = time.time() + args.wait
    pending = dict(CHECKS)
    results: dict[str, str] = {}
    while True:
        for name, fn in list(pending.items()):
            try:
                results[name] = "OK   " + fn(env)
                del pending[name]
            except Exception as e:  # noqa: BLE001
                results[name] = f"FAIL {type(e).__name__}: {e}"
        if not pending or time.time() >= deadline:
            break
        time.sleep(3)

    for name in CHECKS:
        print(f"{name:<9} {results[name]}")
    return 1 if pending else 0


if __name__ == "__main__":
    sys.exit(main())
