#!/usr/bin/env bash
# Khởi động Space: Postgres -> nạp kho mẫu -> API (nội bộ :8000) -> UI (:7860).
set -euo pipefail

# Mật khẩu DB sinh ngẫu nhiên mỗi lần khởi động (DB chỉ nghe 127.0.0.1, không ra ngoài container)
export POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-$(python -c 'import secrets; print(secrets.token_urlsafe(24))')}"
export POSTGRES_RO_PASSWORD="${POSTGRES_RO_PASSWORD:-$(python -c 'import secrets; print(secrets.token_urlsafe(24))')}"
export PGDATA=/tmp/pgdata

if [ ! -s "$PGDATA/PG_VERSION" ]; then
  echo "$POSTGRES_PASSWORD" > /tmp/pgpass
  initdb -U "$POSTGRES_USER" --auth=scram-sha-256 --pwfile=/tmp/pgpass -E UTF8 >/dev/null
  rm -f /tmp/pgpass
fi
pg_ctl -w -l /tmp/postgres.log -o "-c listen_addresses=127.0.0.1 -k /tmp" start
PGPASSWORD="$POSTGRES_PASSWORD" createdb -h 127.0.0.1 -U "$POSTGRES_USER" "$POSTGRES_DB" 2>/dev/null || true

python scripts/seed_demo.py

uvicorn app.api.main:app --host 127.0.0.1 --port 8000 &
for i in $(seq 1 60); do curl -fs 127.0.0.1:8000/health >/dev/null && break; sleep 1; done

exec streamlit run ui/app.py --server.address=0.0.0.0 --server.port=7860 \
  --server.maxUploadSize=10 --browser.gatherUsageStats=false
