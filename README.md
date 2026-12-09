# vn-docai-agent — Vietnamese Document AI Agent

Hệ thống agent đọc ảnh hoá đơn tiếng Việt, trích xuất dữ liệu có cấu trúc và trả lời câu hỏi chi tiêu,
có bộ đánh giá định lượng, tracing và deploy. *(Đang xây dựng — xem [RESULTS.md](RESULTS.md).)*

## Tiến độ

| Tuần | Nội dung | Trạng thái |
|---|---|---|
| 1 | Khung repo, Docker, schema Pydantic, dữ liệu (200 hoá đơn tổng hợp + 150 ảnh thật MC-OCR), `eval/extraction.py` | Xong |
| 2 | Pipeline OCR + 3 baseline trích xuất (regex / VLM / OCR + LLM), bảng so sánh | Xong |
| 3 | Extractor agent LangGraph (ảnh + OCR → Gemini, self-check + retry, phân loại, lưu Postgres) | Xong trên dev (F1 0.988); số trên test đang chờ quota API |
| 4 | Bộ 60 câu hỏi, retriever bge-m3 + Qdrant (BM25 / dense / hybrid), tool SQL chỉ đọc, Analyst agent, API `/upload` `/chat` | Code xong, recall@5 hybrid 0.797; chấm Q&A đang chờ quota API |
| 5 | CI có eval tập con, tracing Langfuse, so sánh Gemini với Qwen2.5-7B tự host | Xong (Gemini F1 0.935 vs Qwen 0.724 trên tổng hợp; ngang nhau trên ảnh thật) |
| 6 | UI Streamlit + Docker | UI chạy local; deploy công khai tạm dừng (bộ deploy Hugging Face Spaces chuẩn bị sẵn trong `spaces/`) |

## Kiến trúc

```mermaid
flowchart LR
    U[Người dùng<br/>Streamlit UI] -->|ảnh| API[FastAPI<br/>/upload /chat]
    U -->|câu hỏi| API
    subgraph EX[Extractor agent · LangGraph]
        direction LR
        OCR[OCR<br/>PaddleOCR + VietOCR] --> X[Gemini đa phương thức<br/>ảnh + văn bản OCR → JSON]
        X --> V{Self-check<br/>Pydantic + tổng = Σ món − giảm giá}
        V -->|lỗi, retry ≤ 2<br/>kèm phản hồi lỗi| X
        V -->|khớp / hết lượt| C[Phân loại<br/>danh mục] --> S[(Lưu)]
    end
    subgraph AN[Analyst agent · LangGraph]
        direction LR
        P[Router + lập kế hoạch<br/>1 lời gọi LLM] -->|tính toán| SQL[Tool SQL<br/>chỉ SELECT, user chỉ đọc]
        P -->|ngữ nghĩa| R[Hybrid search<br/>BM25 + bge-m3, RRF]
        SQL -->|lỗi SQL, ≤ 3 lần| P
        SQL --> A[Trả lời<br/>+ trích dẫn hoá đơn]
        R --> A
    end
    API --> EX
    API --> AN
    S --> PG[(PostgreSQL)]
    S --> QD[(Qdrant)]
    SQL --> PG
    R --> QD
    EX -.trace.-> LF[Langfuse]
    AN -.trace.-> LF
```

## Kết quả tuần 2 — baseline trích xuất (tập test khoá)

| Baseline | Field F1 tổng hợp (n=60) | Field F1 ảnh thật MC-OCR (n=46) | Total exact-match (tổng hợp / MC-OCR) | Latency p50 | Chi phí / ảnh |
|---|---|---|---|---|---|
| A — OCR + regex | 0.841 | 0.840 | 0.817 / 0.783 | 2.2 s | 0 |
| B — chỉ VLM (Qwen2.5-VL-3B) | 0.816 | 0.712 | 0.750 / 0.587 | 19.6 s (Colab T4) | 0 |
| **C — OCR + LLM (Gemini 3.5 flash-lite)** | **0.935** | **0.894** | **0.950 / 0.978** | 4.0 s | $0.00127 |

Baseline tốt nhất (C) vượt 0.9, nên mục tiêu của hệ agent được nâng lên. B có 12/106 output hỏng, do tràn số fp16 trên T4.
Chi tiết (F1 từng trường, top-5 lỗi mỗi baseline, ghi chú về cách đo): [RESULTS.md](RESULTS.md).

## Chạy hạ tầng local

Yêu cầu: Docker Desktop (≥ 6 GB RAM cho Docker), Python 3.10+.

```bash
git clone https://github.com/Hoang200805-iuh/Vietnamese---Document---Agent-.git vn-docai-agent
cd vn-docai-agent
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
python scripts/init_env.py          # sinh .env với bí mật ngẫu nhiên (không commit file này)
# thêm GEMINI_API_KEY vào .env
docker compose up -d --build        # api + ui + postgres, qdrant, langfuse (+ clickhouse, redis, minio)
python scripts/check_services.py --wait 120
```

Lần đầu API tải model OCR và bge-m3 vào volume (vài phút). Trọng số VietOCR lấy từ vocr.vn, nơi chứng chỉ HTTPS
đã hết hạn: nếu tải lỗi, chép file `vietocr_vgg_transformer.pth` vào `.cache/models/` hoặc đặt `VIETOCR_WEIGHTS_URL`
trỏ tới bản mirror; file luôn được kiểm tra SHA-256 trước khi dùng.

| Service | Địa chỉ |
|---|---|
| UI (Streamlit) | http://localhost:8501 |
| API (FastAPI) | http://localhost:8000/docs |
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
scripts/    tiện ích: init_env, check_services, synth_receipts, import_*, run_baseline, report_baselines
colab/      notebook + script chạy Baseline B trên Colab T4
ui/         giao diện (tuần 6)
```

## Dữ liệu

```bash
python scripts/synth_receipts.py --n 200 --seed 42   # 200 hoá đơn tổng hợp + nhãn
python scripts/import_web_images.py                  # nhập ảnh thật từ web
python scripts/redact.py                             # che thông tin cá nhân
```

Chi tiết: [data/README.md](data/README.md). Ví dụ ảnh tổng hợp: `data/samples/synth/`.

## Chạy các baseline trích xuất

Cài thêm OCR (thứ tự cài và lý do: xem đầu file [requirements-ocr.txt](requirements-ocr.txt)):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ocr.txt
pip install --no-deps vietocr==0.3.13
```

```bash
python scripts/run_baseline.py --method rules  --split dev              # A: OCR + regex
python scripts/run_baseline.py --method gemini --split dev              # C: OCR + Gemini (cần GEMINI_API_KEY trong .env)
python scripts/run_baseline.py --method vlm-hf --split dev --limit 20   # B: Qwen2.5-VL-3B qua transformers (GPU)
python scripts/report_baselines.py --split test --out outputs/reports/week2_test.md   # bảng so sánh + top-5 lỗi
```

Kết quả model được cache theo hash(ảnh + prompt + model) trong `.cache/`, nên chạy lại không tốn thêm API.
Cấu hình từng baseline (model, prompt, giá token, phần cứng) nằm ở [eval/configs/baselines.yaml](eval/configs/baselines.yaml).

**Chạy B trên Colab** (khi GPU local không đủ):
1. `python scripts/pack_colab_vlm.py` tạo `outputs/colab/vlm_job.zip` và notebook `colab/vlm_baseline_b.ipynb`.
2. Mở notebook trên Colab với runtime T4 GPU, chạy hết các cell, rồi tải `vlm-hf-results.zip` về.
3. `python scripts/import_colab_vlm.py vlm-hf-results.zip` nhập kết quả về máy.

Gói zip này chứa ảnh MC-OCR, chỉ lưu ở Drive cá nhân, không chia sẻ công khai.

## Chạy agent và hỏi đáp

```bash
# Tuần 3: Extractor agent (cần GEMINI_API_KEY); --retries 0 / --no-image cho ablation
python scripts/run_agent.py --split dev --save-db
python scripts/report_baselines.py --split dev --config eval/configs/week3.yaml

# Tuần 4: dựng kho hỏi đáp (Postgres qa_agent / qa_gold + Qdrant + user chỉ đọc docai_ro)
python scripts/make_qa.py                         # data/qa_questions.jsonl
python scripts/build_qa_db.py
python -m eval.retrieval --split test --schema qa_agent      # recall@5 cho BM25 / dense / hybrid
python -m eval.qa --split test --judge                        # độ chính xác Q&A theo loại câu hỏi

uvicorn app.api.main:app --reload                 # POST /upload (ảnh hoá đơn), POST /chat {"question": ...}
streamlit run ui/app.py                           # UI: upload ảnh / chọn hoá đơn mẫu, xem JSON, khung chat
```

## Đổi model, tracing, CI (tuần 5)

- **Đổi LLM bằng 1 biến**: `LLM_PROVIDER=gemini` (mặc định) hoặc `LLM_PROVIDER=ollama` (Qwen2.5-7B 4-bit tự host,
  `OLLAMA_MODEL`, `OLLAMA_URL`). Hai client chung interface `generate(system, prompt, schema)` ([app/llm/](app/llm/)).
  Baseline C với model mở: `python scripts/run_baseline.py --method ollama --split test`.
- **Tracing Langfuse** ([app/tracing.py](app/tracing.py)): mỗi request là 1 trace, mỗi node LangGraph 1 span, mỗi lời
  gọi LLM 1 generation (token, chi phí USD, latency thật). Tự tắt khi thiếu key hoặc server không chạy.
  Tổng hợp latency p50/p95 từng bước và chi phí: `python scripts/langfuse_report.py --name extract:agent`.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): mỗi lần push chạy toàn bộ pytest với Postgres thật,
  cộng eval tập con ([tests/test_eval_ci.py](tests/test_eval_ci.py)): phát lại output model đã ghi
  (`scripts/make_ci_fixtures.py`) qua code thật của agent và tool SQL, CI đỏ nếu F1 / độ chính xác tụt dưới ngưỡng.
  CI không gọi API, không cần GPU hay OCR.

## Quy tắc dữ liệu

- Ảnh gốc để trong `data/raw/` (bị `.gitignore`), chỉ đưa ảnh **đã che thông tin cá nhân** vào repo.
- Tập test chỉ chạy khi báo cáo; không bao giờ chỉnh prompt theo tập test.
- Ảnh MC-OCR 2021 (license không rõ) không đưa lên repo; tải lại bằng `scripts/import_mcocr.py`. Các nhãn đã sửa được ghi kèm lý do trong `data/mcocr_label_fixes.json`.
