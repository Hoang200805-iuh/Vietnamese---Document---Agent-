"""Đóng gói lượt chạy Vintern-1B-v3.5 (ảnh -> JSON) để chạy trên Colab T4.

    python scripts/pack_colab_vintern.py          # -> outputs/colab/vintern_job.zip + colab/vintern.ipynb
    (Colab: chạy hết notebook, tải vintern-cache.zip về)
    python scripts/import_colab_agent.py <vintern-cache.zip>
    python scripts/run_baseline.py --method vintern --split dev       # chấm từ cache, không cần GPU

Gói có ảnh MC-OCR (license không rõ, có thể còn thông tin cá nhân): chỉ để trong Google Drive CÁ NHÂN,
không chia sẻ. Vintern được train trên ảnh MC-OCR (Viet-Receipt-VQA) -> điểm MC-OCR không đáng tin.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "colab" / "vintern_job.zip"
NB = ROOT / "colab" / "vintern.ipynb"
DRIVE_DIR = "/content/drive/MyDrive/vn-docai"
CODE = [
    "app/__init__.py", "app/cache.py", "app/schemas.py", "app/normalize.py",
    "app/baselines/__init__.py", "app/baselines/llm.py", "app/baselines/vlm.py", "app/baselines/vintern.py",
    "app/ocr/__init__.py", "app/ocr/preprocess.py", "colab/run_vintern.py",
]


def notebook() -> dict:
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    cells = [
        md("# Vintern-1B-v3.5 đọc thẳng ảnh hoá đơn → JSON (chạy theo lô trên T4)\n\n"
           "1. **Runtime → Change runtime type → T4 GPU**.\n"
           "2. Chạy cell 1: cho phép truy cập Drive; lần đầu chọn `vintern_job.zip` trên máy.\n"
           "3. Chạy lần lượt các cell. Bị ngắt thì chạy lại từ cell 1: ảnh đã xong nằm trong Drive, được bỏ qua.\n"
           "4. Cell cuối tải `vintern-cache.zip` về máy."),
        code("import os, shutil\n"
             "from google.colab import drive, files\n"
             "drive.mount('/content/drive')\n"
             f"DRIVE = '{DRIVE_DIR}'\n"
             "os.makedirs(f'{DRIVE}/vintern-cache/vintern', exist_ok=True)\n"
             "job = f'{DRIVE}/vintern_job.zip'\n"
             "if not os.path.exists(job):\n"
             "    print('Chưa có vintern_job.zip trong Drive -> chọn file trên máy:')\n"
             "    up = files.upload()\n"
             "    shutil.move(next(iter(up)), job)\n"
             "!rm -rf /content/job && unzip -q -o {job} -d /content/job\n"
             "# cache ghi thẳng vào Drive -> không mất khi Colab ngắt\n"
             "!ln -sfn {DRIVE}/vintern-cache /content/job/.cache\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        code("# Code của Vintern (InternVL) chỉ chạy với transformers 4.x; Colab cài sẵn 5.x -> ép đúng bộ phiên bản\n"
             '!pip install -q "transformers==4.57.6" "tokenizers>=0.22,<0.23" "huggingface_hub>=0.34,<1.0" '
             "timm einops python-dotenv accelerate\n"
             "import subprocess\n"
             "v = subprocess.check_output(['python', '-c', 'import transformers; print(transformers.__version__)'],"
             " text=True).strip()\n"
             "print('transformers', v)\n"
             "assert v.startswith('4.'), 'Vẫn là transformers ' + v + ' -> xem lỗi pip ở trên'"),
        md("## Dev (245 ảnh) — để so sánh với các model khác"),
        code("!cd /content/job && python colab/run_vintern.py --split dev --batch 8"),
        md("## Test (106 ảnh) — chỉ chấm ở máy sau khi đã xem kết quả dev"),
        code("!cd /content/job && python colab/run_vintern.py --split test --batch 8"),
        md("## Nén cache để tải về"),
        code("!cd /content/job/.cache/ && rm -f /content/vintern-cache.zip && zip -q -r /content/vintern-cache.zip vintern\n"
             "!cp /content/vintern-cache.zip {DRIVE}/\n"
             "files.download('/content/vintern-cache.zip')"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = json.dumps(notebook(), ensure_ascii=False, indent=1)
    NB.write_text(nb, encoding="utf-8")
    n_img = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            z.write(ROOT / f, f)
        for split in ("dev", "test"):
            ids_path = ROOT / "data" / split / "ids.txt"
            z.write(ids_path, f"data/{split}/ids.txt")
            for rid in ids_path.read_text(encoding="utf-8").split():
                img = ROOT / "data" / rid.split("_", 1)[0] / "images" / f"{rid}.jpg"
                if not img.exists():
                    print(f"  bỏ qua (không có ảnh): {rid}")
                    continue
                z.write(img, f"data/{rid.split('_', 1)[0]}/images/{rid}.jpg")
                n_img += 1
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.0f} MB, {n_img} ảnh)\nNotebook: {NB}")


if __name__ == "__main__":
    main()
