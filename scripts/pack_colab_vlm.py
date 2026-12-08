"""Đóng gói Baseline B để chạy trên Colab/Kaggle: code tối thiểu + ảnh dev/test + notebook -> 1 file zip.

    python scripts/pack_colab_vlm.py                 # -> outputs/colab/vlm_job.zip
    (chạy trên Colab xong, tải vlm-hf-results.zip về)
    python scripts/import_colab_vlm.py <đường dẫn vlm-hf-results.zip>

Gói có ảnh MC-OCR (license không rõ, chỉ dùng nội bộ): chỉ tải lên Google Drive/Kaggle CÁ NHÂN ở chế độ
riêng tư, không chia sẻ công khai.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "colab" / "vlm_job.zip"

CODE = [
    "app/__init__.py", "app/cache.py", "app/schemas.py", "app/normalize.py",
    "app/baselines/__init__.py", "app/baselines/llm.py", "app/baselines/vlm.py", "app/baselines/vlm_hf.py",
    "app/ocr/__init__.py", "app/ocr/preprocess.py", "colab/run_vlm.py",
]

DRIVE_DIR = "/content/drive/MyDrive/vn-docai"


def notebook() -> dict:
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    cells = [
        md("# Baseline B — Qwen2.5-VL-3B đọc thẳng ảnh hoá đơn → JSON\n\n"
           "1. **Runtime → Change runtime type → T4 GPU**.\n"
           "2. Chạy cell 1: cho phép truy cập Google Drive. Thư mục `MyDrive/vn-docai/` được tạo tự động. "
           "Lần đầu sẽ hiện nút **Choose Files** → chọn `vlm_job.zip` trên máy (lưu vào Drive, lần sau không phải tải lại).\n"
           "3. Chạy lần lượt các cell còn lại. Bị ngắt giữa chừng thì chạy lại từ cell 1: ảnh đã xong được bỏ qua "
           "(kết quả ghi thẳng vào Drive sau mỗi ảnh).\n"
           "4. Cell cuối tự tải `vlm-hf-results.zip` về máy (hoặc lấy trong Drive: `MyDrive/vn-docai/`)."),
        code("import os, shutil\n"
             "from google.colab import drive, files\n"
             "drive.mount('/content/drive')\n"
             f"DRIVE = '{DRIVE_DIR}'\n"
             "os.makedirs(DRIVE, exist_ok=True)\n"
             "job = f'{DRIVE}/vlm_job.zip'\n"
             "if not os.path.exists(job):\n"
             "    print('Chưa có vlm_job.zip trong Drive -> chọn file trên máy:')\n"
             "    up = files.upload()\n"
             "    shutil.move(next(iter(up)), job)\n"
             "!unzip -q -o {job} -d /content/job\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        code('!pip install -q "transformers==4.57.6" accelerate python-dotenv'),
        md("## Tập test (106 ảnh, ~20–30 phút trên T4)"),
        code(f"!cd /content/job && python colab/run_vlm.py --split test --out {DRIVE_DIR}/vlm-hf"),
        md("## (Tuỳ chọn) Tập dev (245 ảnh) — dùng cho phân tích lỗi / chỉnh prompt ở tuần 3"),
        code(f"!cd /content/job && python colab/run_vlm.py --split dev --out {DRIVE_DIR}/vlm-hf"),
        md("## Nén kết quả để tải về"),
        code(f"!cd {DRIVE_DIR} && rm -f vlm-hf-results.zip && zip -qr vlm-hf-results.zip vlm-hf && ls -la vlm-hf-results.zip\n"
             f"files.download('{DRIVE_DIR}/vlm-hf-results.zip')"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_img = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            z.write(ROOT / f, f)
        nb = json.dumps(notebook(), ensure_ascii=False, indent=1)
        (ROOT / "colab" / "vlm_baseline_b.ipynb").write_text(nb, encoding="utf-8")
        z.writestr("colab/vlm_baseline_b.ipynb", nb)
        for split in ("test", "dev"):
            ids_path = ROOT / "data" / split / "ids.txt"
            z.write(ids_path, f"data/{split}/ids.txt")
            for rid in ids_path.read_text(encoding="utf-8").split():
                src = rid.split("_", 1)[0]
                img = ROOT / "data" / src / "images" / f"{rid}.jpg"
                if not img.exists():
                    raise SystemExit(f"Thiếu ảnh {img} — sinh/tải lại dữ liệu trước (xem data/README.md)")
                z.write(img, f"data/{src}/images/{rid}.jpg")
                n_img += 1
    print(f"Đã tạo {OUT} ({OUT.stat().st_size / 1e6:.0f} MB, {n_img} ảnh)")
    print(f"Notebook: colab/vlm_baseline_b.ipynb — mở bằng Colab (File → Upload notebook)")


if __name__ == "__main__":
    main()
