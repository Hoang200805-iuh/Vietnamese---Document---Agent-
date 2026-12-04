#!/bin/bash
# Chạy 1 lần khi volume postgres còn trống: tạo DB riêng cho Langfuse.
set -euo pipefail
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
  SELECT 'CREATE DATABASE ${LANGFUSE_DB}'
  WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${LANGFUSE_DB}')\gexec
EOSQL
