"""Đóng gói lượt fine-tune Qwen2.5-7B (hướng 2) để chạy trên Colab T4.

    python scripts/build_sft_data.py --n 3500 --seed 777          # -> data/sft/sft.jsonl
    python scripts/pack_colab_finetune.py                         # -> outputs/colab/finetune_job.zip + colab/finetune_qwen.ipynb
    (Colab: chạy hết notebook, tải finetune-cache.zip về)
    python scripts/import_colab_agent.py <finetune-cache.zip>
    # CHỌN cấu hình trên DEV:
    $env:OLLAMA_MODEL="qwen-receipt-sft"; python scripts/run_agent.py --provider ollama --split dev --retries 0 --cache-only --name agent-qwen-sft-r0
    # rồi mới chấm test MỘT lần với cấu hình đã chọn.

Gói chứa VĂN BẢN OCR của dev + test, gồm cả ảnh thật MC-OCR (license không rõ, có thể còn thông tin cá nhân):
chỉ để trong Google Drive CÁ NHÂN, không chia sẻ. Dữ liệu train (sft.jsonl) chỉ là hoá đơn tổng hợp.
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

from scripts.pack_colab_agent import CODE, DRIVE_DIR  # noqa: E402

OUT = ROOT / "outputs" / "colab" / "finetune_job.zip"
NB = ROOT / "colab" / "finetune_qwen.ipynb"
SFT = ROOT / "data" / "sft" / "sft.jsonl"
FT_CODE = CODE + ["colab/train_qwen_sft.py"]
BASE = "qwen2.5:7b-instruct-q4_K_M"
FT = "qwen-receipt-sft"


def notebook() -> dict:
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    cells = [
        md("# Hướng 2 — Fine-tune Qwen2.5-7B (QLoRA, Unsloth) cho trích xuất hoá đơn\n\n"
           "1. **Runtime → Change runtime type → T4 GPU**.\n"
           "2. Chạy cell 1: cho phép truy cập Drive; lần đầu chọn `finetune_job.zip` trên máy.\n"
           "3. Train ~1,5–2,5 giờ. Colab ngắt thì chạy lại cell 1, 2, 3: tự resume từ checkpoint trong Drive.\n"
           "4. Đánh giá trên **dev** (chọn cấu hình). Cell test chỉ sinh dự đoán; chấm test ở máy SAU khi đã chốt trên dev.\n"
           "5. Cell cuối tải `finetune-cache.zip` về máy."),
        code("import os, shutil\n"
             "from google.colab import drive, files\n"
             "drive.mount('/content/drive')\n"
             f"DRIVE = '{DRIVE_DIR}'\n"
             "RUN = f'{DRIVE}/sft-run1'\n"
             "os.makedirs(f'{DRIVE}/finetune-cache', exist_ok=True)\n"
             "job = f'{DRIVE}/finetune_job.zip'\n"
             "if not os.path.exists(job):\n"
             "    print('Chưa có finetune_job.zip trong Drive -> chọn file trên máy:')\n"
             "    up = files.upload()\n"
             "    shutil.move(next(iter(up)), job)\n"
             "!rm -rf /content/job && unzip -q -o {job} -d /content/job\n"
             "!ln -sfn {DRIVE}/finetune-cache /content/job/.cache\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        code("!pip install -q unsloth\n"
             "!pip install -q langgraph==1.2.25 python-dotenv rapidfuzz\n"
             "import unsloth, trl, transformers; print(unsloth.__version__, trl.__version__, transformers.__version__)"),
        md("## Train (QLoRA r=32 rsLoRA, 2 epoch, loss chỉ trên JSON) + xuất GGUF q4_k_m\n"
           "Muốn thử nhanh trước: thêm `--limit 64 --epochs 0.2`."),
        code("!cd /content/job && python colab/train_qwen_sft.py --data sft.jsonl --out {RUN}\n"
             "# Nếu train xong mà bước xuất GGUF lỗi: chạy lại với --export-only"),
        code("# Ollama: dùng ĐÚNG template chat của model gốc cho bản fine-tune (khớp lúc train)\n"
             "!apt-get -qq update && apt-get -qq install -y zstd pciutils > /dev/null\n"
             "!curl -fsSL https://ollama.com/install.sh | sh\n"
             "import glob, subprocess, time, urllib.request\n"
             "OLLAMA = shutil.which('ollama') or '/usr/local/bin/ollama'\n"
             "assert os.path.exists(OLLAMA), 'Cài Ollama thất bại: xem lỗi install.sh ở trên'\n"
             "subprocess.Popen([OLLAMA, 'serve'], stdout=open('/content/ollama.log', 'w'), stderr=subprocess.STDOUT)\n"
             "for _ in range(60):\n"
             "    try:\n"
             "        urllib.request.urlopen('http://127.0.0.1:11434/api/version'); break\n"
             "    except Exception:\n"
             "        time.sleep(1)\n"
             f"!ollama pull {BASE}\n"
             "ggufs = sorted(glob.glob('/content/gguf*/**/*.gguf', recursive=True), key=os.path.getsize)\n"
             "ggufs = [g for g in ggufs if 'Q4_K_M' in g.upper()] or ggufs\n"
             "assert ggufs, 'Không thấy file .gguf — chạy lại cell train với --export-only'\n"
             "print('GGUF:', ggufs[-1], os.path.getsize(ggufs[-1]) // 2**20, 'MB')\n"
             f"base_mf = subprocess.check_output([OLLAMA, 'show', '{BASE}', '--modelfile'], text=True)\n"
             "lines = base_mf.splitlines()\n"
             "i = next(k for k, l in enumerate(lines) if l.startswith('FROM '))\n"
             "lines[i] = 'FROM ' + ggufs[-1]\n"
             "open('/content/Modelfile', 'w').write('\\n'.join(lines))\n"
             f"!ollama create {FT} -f /content/Modelfile\n"
             "!ollama list"),
        md("## Đánh giá trên DEV (chọn cấu hình) — mỗi lượt ~25–35 phút"),
        code(f"!cd /content/job && python colab/run_agent_ollama.py --model {FT} --texts ocr_texts_dev.json --retries 0\n"
             f"!cd /content/job && python colab/run_agent_ollama.py --model {FT} --texts ocr_texts_dev.json --retries 2\n"
             "!grep -i -E 'gpu|cuda|offload' /content/ollama.log | tail -3"),
        md("## Baseline Qwen gốc trên DEV (cùng điều kiện, để so sánh công bằng)"),
        code(f"!cd /content/job && python colab/run_agent_ollama.py --model {BASE} --texts ocr_texts_dev.json --retries 0"),
        md("## Sinh dự đoán TEST (chỉ chấm ở máy sau khi đã chốt cấu hình trên dev)"),
        code(f"!cd /content/job && python colab/run_agent_ollama.py --model {FT} --texts ocr_texts_test.json --retries 0\n"
             f"!cd /content/job && python colab/run_agent_ollama.py --model {FT} --texts ocr_texts_test.json --retries 2"),
        md("## Nén cache + log train để tải về"),
        code("!cd /content/job/.cache/ && zip -q -r /content/finetune-cache.zip agent_ollama\n"
             "!cd {RUN} && zip -q -j /content/finetune-cache.zip log_history.json\n"
             "!cp /content/finetune-cache.zip {DRIVE}/\n"
             "files.download('/content/finetune-cache.zip')"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    assert SFT.exists(), f"Chưa có {SFT}: chạy scripts/build_sft_data.py trước"
    from app.dataset import load_split
    from app.ocr.engine import OCREngine
    ocr = OCREngine()
    texts = {}
    for split in ("dev", "test"):
        texts[split] = {}
        for s in load_split(split):
            if not s.has_label:
                continue
            r = ocr.run(s.image_path)
            if not r.cached:
                print(f"  (OCR chưa có trong cache, vừa chạy mới: {s.id})")
            texts[split][s.id] = r.text
    # kiểm tra rò rỉ lần cuối: không văn bản OCR dev/test nào nằm trong dữ liệu train
    sft_users = {json.loads(l)["messages"][1]["content"] for l in SFT.read_text(encoding="utf-8").splitlines()}
    leak = [i for sp in texts.values() for i, t in sp.items() if len(t) > 20 and any(t in u for u in sft_users)]
    assert not leak, f"văn bản OCR dev/test xuất hiện trong sft.jsonl: {leak[:5]}"

    NB.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FT_CODE:
            z.write(ROOT / f, f)
        z.write(SFT, "sft.jsonl")
        for split, t in texts.items():
            z.writestr(f"ocr_texts_{split}.json", json.dumps(t, ensure_ascii=False))
    print(f"{len(sft_users)} mẫu SFT, dev {len(texts['dev'])} / test {len(texts['test'])} hoá đơn, "
          f"{len(FT_CODE)} file code -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"Notebook -> {NB}")


if __name__ == "__main__":
    main()
