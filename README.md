# vn-docai-agent — Vietnamese Document AI Agent

Hệ thống agent đọc ảnh hoá đơn tiếng Việt, trích xuất dữ liệu có cấu trúc và trả lời câu hỏi chi tiêu,
có bộ đánh giá định lượng, tracing và deploy. *(Đang xây dựng — xem [RESULTS.md](RESULTS.md).)*

## Chạy hạ tầng local

Yêu cầu: Docker Desktop (≥ 6 GB RAM cho Docker), Python 3.10+.

```bash
git clone https://github.com/Hoang200805-iuh/Vietnamese---Document---Agent-.git vn-docai-agent
cd vn-docai-agent
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
python scripts/init_env.py          # sinh .env với bí mật ngẫu nhiên (không commit file này)
docker compose up -d                # postgres, qdrant, langfuse (+ clickhouse, redis, minio)
python scripts/check_services.py --wait 120
```

| Service | Địa chỉ |
|---|---|
| PostgreSQL | `localhost:5432` (DB `docai`) |
| Qdrant dashboard | http://localhost:6333/dashboard |
| Langfuse UI | http://localhost:3000 (tài khoản in ra khi chạy `init_env.py`) |

## Cấu trúc repo

```
app/        agents (LangGraph), ocr, llm, db, api, schemas.py
eval/       extraction.py, retrieval.py, qa.py, configs/
data/       dev/, test/ (ảnh + nhãn JSON; test khoá), qa_questions.jsonl
tests/      pytest: unit + eval tập con cho CI
datagen/    bộ sinh hoá đơn tổng hợp (catalog, render, augment)
scripts/    tiện ích: init_env, check_services, synth_receipts, import_web_images, redact
ui/         giao diện (tuần 6)
```

## Dữ liệu

```bash
python scripts/synth_receipts.py --n 200 --seed 42   # 200 hoá đơn tổng hợp + nhãn
python scripts/import_web_images.py                  # nhập ảnh thật từ web
python scripts/redact.py                             # che thông tin cá nhân
```

Chi tiết: [data/README.md](data/README.md). Ví dụ ảnh tổng hợp: `data/samples/synth/`.

## Quy tắc dữ liệu

- Ảnh gốc để trong `data/raw/` (bị `.gitignore`), chỉ đưa ảnh **đã che thông tin cá nhân** vào repo.
- Tập test chỉ chạy khi báo cáo; không bao giờ chỉnh prompt theo tập test.
