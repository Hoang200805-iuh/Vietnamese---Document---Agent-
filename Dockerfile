# Image cho API (OCR + agent) và UI. Bản CPU: chạy được trên máy chủ không GPU (Lightsail).
#   docker compose up -d --build            # build cả 2 target qua docker-compose.yml
# Model (VietOCR, PaddleOCR, bge-m3) KHÔNG đóng vào image: tải lần đầu vào volume, chạy lại không tải nữa.

# ---------- API ----------
FROM python:3.10-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# torch bản CPU trước (bản mặc định trên PyPI kéo theo ~3 GB thư viện CUDA)
RUN pip install torch==2.6.0+cpu torchvision==0.21.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ocr.txt ./
RUN pip install -r requirements.txt \
    && grep -v -E '^(bitsandbytes|accelerate)' requirements-ocr.txt > /tmp/req-ocr.txt \
    && pip install -r /tmp/req-ocr.txt \
    && pip install --no-deps vietocr==0.3.13
COPY app ./app
COPY eval ./eval
COPY scripts ./scripts
RUN useradd -m -u 1000 docai && mkdir -p /app/.cache /app/data/uploads && chown -R docai /app
USER docai
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs localhost:8000/health || exit 1
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------- UI ----------
FROM python:3.10-slim AS ui
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install streamlit==1.65.0 httpx==0.29.0
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY data/samples/synth/images ./data/samples/synth/images
RUN useradd -m -u 1000 docai
USER docai
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
