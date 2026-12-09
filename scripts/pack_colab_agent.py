"""Đóng gói lượt chạy "agent + Qwen2.5-7B" (tuần 5, hướng 1) để chạy trên Colab GPU.

    python scripts/pack_colab_agent.py                  # -> outputs/colab/agent_ollama_job.zip + colab/agent_ollama.ipynb
    (Colab: chạy hết notebook, tải agent-ollama-cache.zip về)
    python scripts/import_colab_agent.py <agent-ollama-cache.zip>
    python scripts/run_agent.py --provider ollama --split test --cache-only               # chấm điểm, có retry
    python scripts/run_agent.py --provider ollama --split test --retries 0 --cache-only   # không retry

Gói chứa VĂN BẢN OCR của tập test, gồm cả ảnh thật MC-OCR (license không rõ, có thể còn thông tin cá nhân):
chỉ để trong Google Drive CÁ NHÂN, không chia sẻ.
"""
from __future__ import annotations

import json
import sys
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

OUT = ROOT / "outputs" / "colab" / "agent_ollama_job.zip"
NB = ROOT / "colab" / "agent_ollama.ipynb"
DRIVE_DIR = "/content/drive/MyDrive/vn-docai"
CODE = [
    "app/__init__.py", "app/cache.py", "app/schemas.py", "app/normalize.py", "app/tracing.py",
    "app/agents/__init__.py", "app/agents/graph.py", "app/agents/extractor.py", "app/agents/category.py",
    "app/baselines/__init__.py", "app/baselines/llm.py", "app/baselines/vlm.py",
    "app/ocr/__init__.py", "app/ocr/preprocess.py", "app/llm/__init__.py", "app/llm/ollama.py",
    "colab/run_agent_ollama.py",
]


def notebook() -> dict:
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    cells = [
        md("# Tuần 5, hướng 1 — Extractor agent + Qwen2.5-7B (Ollama) trên GPU\n\n"
           "1. **Runtime → Change runtime type → T4 GPU**.\n"
           "2. Chạy cell 1: cho phép truy cập Google Drive; lần đầu chọn `agent_ollama_job.zip` trên máy.\n"
           "3. Chạy lần lượt các cell. Bị ngắt thì chạy lại từ cell 1: lời gọi đã xong nằm trong Drive, được bỏ qua.\n"
           "4. Cell cuối tải `agent-ollama-cache.zip` về máy."),
        code("import os, shutil\n"
             "from google.colab import drive, files\n"
             "drive.mount('/content/drive')\n"
             f"DRIVE = '{DRIVE_DIR}'\n"
             "os.makedirs(f'{DRIVE}/agent-ollama-cache', exist_ok=True)\n"
             "job = f'{DRIVE}/agent_ollama_job.zip'\n"
             "if not os.path.exists(job):\n"
             "    print('Chưa có agent_ollama_job.zip trong Drive -> chọn file trên máy:')\n"
             "    up = files.upload()\n"
             "    shutil.move(next(iter(up)), job)\n"
             "!rm -rf /content/job && unzip -q -o {job} -d /content/job\n"
             "# cache ghi thẳng vào Drive -> không mất khi Colab ngắt\n"
             "!ln -sfn {DRIVE}/agent-ollama-cache /content/job/.cache\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        code("# zstd: bản Ollama mới đóng gói .tar.zst; pciutils: để installer nhận GPU\n"
             "!apt-get -qq update && apt-get -qq install -y zstd pciutils > /dev/null\n"
             "!curl -fsSL https://ollama.com/install.sh | sh\n"
             "import os, shutil, subprocess, time, urllib.request\n"
             "OLLAMA = shutil.which('ollama') or '/usr/local/bin/ollama'\n"
             "assert os.path.exists(OLLAMA), 'Cài Ollama thất bại: xem thông báo lỗi của install.sh ở trên'\n"
             "subprocess.Popen([OLLAMA, 'serve'], stdout=open('/content/ollama.log', 'w'), stderr=subprocess.STDOUT)\n"
             "for _ in range(60):\n"
             "    try:\n"
             "        urllib.request.urlopen('http://127.0.0.1:11434/api/version'); break\n"
             "    except Exception:\n"
             "        time.sleep(1)\n"
             "!ollama --version\n"
             "!ollama pull qwen2.5:7b-instruct-q4_K_M\n"
             "!ollama list\n"
             "!pip install -q langgraph==1.2.25 python-dotenv rapidfuzz"),
        md("## Self-check + retry ≤ 2 (~15–25 phút)"),
        code("!cd /content/job && python colab/run_agent_ollama.py --retries 2"),
        md("## Không retry (gần như lấy hết từ cache của bước trên)"),
        code("!cd /content/job && python colab/run_agent_ollama.py --retries 0\n"
             "!grep -i -E 'gpu|cuda|offload' /content/ollama.log | tail -3"),
        md("## Nén cache để tải về"),
        code("!cd /content/job/.cache/ && zip -q -r /content/agent-ollama-cache.zip agent_ollama\n"
             "!cp /content/agent-ollama-cache.zip {DRIVE}/\n"
             "files.download('/content/agent-ollama-cache.zip')"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from app.dataset import load_split
    from app.ocr.engine import OCREngine
    ocr = OCREngine()
    samples = [s for s in load_split("test") if s.has_label]
    texts = {}
    for s in samples:
        r = ocr.run(s.image_path)
        if not r.cached:
            print(f"  (OCR chưa có trong cache, vừa chạy mới: {s.id})")
        texts[s.id] = r.text
    NB.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            z.write(ROOT / f, f)
        z.writestr("ocr_texts.json", json.dumps(texts, ensure_ascii=False))
        z.writestr("app/agents/__init__.py", "") if not (ROOT / "app/agents/__init__.py").exists() else None
    print(f"{len(texts)} hoá đơn test, {len(CODE)} file code -> {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")
    print(f"Notebook -> {NB}")


if __name__ == "__main__":
    main()
