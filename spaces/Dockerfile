# Hugging Face Space (Docker, CPU basic: 2 vCPU, 16 GB RAM) — 1 container chạy tất cả:
#   Postgres (trong container) + Qdrant nhúng + API FastAPI (:8000, nội bộ) + UI Streamlit (:7860, công khai).
# Dữ liệu nằm trong container: mất khi Space khởi động lại (demo: kho mẫu được nạp lại mỗi lần khởi động).
# Thư mục Space do scripts/build_space.py dựng ra; không build trực tiếp từ repo.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 curl postgresql postgresql-contrib \
    && rm -rf /var/lib/apt/lists/*

# Space chạy với uid 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user PATH=/home/user/.local/bin:/usr/lib/postgresql/15/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt requirements-ocr.txt ./
RUN pip install torch==2.6.0+cpu torchvision==0.21.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt \
    && grep -v -E '^(bitsandbytes|accelerate)' requirements-ocr.txt > /tmp/req-ocr.txt \
    && pip install -r /tmp/req-ocr.txt \
    && pip install --no-deps vietocr==0.3.13

USER user
# Tải sẵn model vào image: khởi động nhanh, không tải lại 2 GB mỗi lần Space thức dậy
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')" \
    && python -c "from paddleocr import TextDetection; TextDetection(model_name='PP-OCRv5_mobile_det', device='cpu', enable_mkldnn=False)"

COPY --chown=user . .
RUN chmod +x start.sh

ENV MULTI_SESSION=1 \
    QDRANT_PATH=/tmp/qdrant \
    POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=5432 POSTGRES_DB=docai POSTGRES_USER=docai \
    LANGFUSE_ENABLED=0 \
    API_URL=http://127.0.0.1:8000 \
    RATE_UPLOAD_PER_HOUR=10 RATE_CHAT_PER_HOUR=30
EXPOSE 7860
CMD ["./start.sh"]
