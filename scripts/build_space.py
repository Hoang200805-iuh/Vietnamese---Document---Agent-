"""Dựng thư mục Hugging Face Space (outputs/space/) và (tuỳ chọn) đẩy lên Hugging Face.

    python scripts/build_space.py                                  # chỉ dựng, để xem trước nội dung
    hf auth login                                                  # 1 lần, token quyền write
    python scripts/build_space.py --push <tài-khoản>/<tên-space>   # tạo Space (nếu chưa có) + upload

Chỉ chép những gì Space cần: code app/ + ui/, kho mẫu TỔNG HỢP (data/demo), 6 ảnh mẫu tổng hợp, trọng số VietOCR.
KHÔNG chép: .env, ảnh/nhãn MC-OCR, tập test, cache, outputs. Sau khi đẩy, thêm secret GEMINI_API_KEY trong
Settings của Space (không bao giờ đưa key vào file).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "space"

FILES = {  # nguồn (trong repo) -> đích (trong Space)
    "spaces/Dockerfile": "Dockerfile",
    "spaces/start.sh": "start.sh",
    "spaces/README.md": "README.md",
    "requirements.txt": "requirements.txt",
    "requirements-ocr.txt": "requirements-ocr.txt",
    "scripts/__init__.py": "scripts/__init__.py",
    "scripts/seed_demo.py": "scripts/seed_demo.py",
    "data/demo/receipts.json": "data/demo/receipts.json",
}
DIRS = {"app": "app", "ui": "ui", "data/samples/synth/images": "data/samples/synth/images"}
WEIGHTS = ".cache/models/vietocr_vgg_transformer.pth"
FORBIDDEN = (".env", "mcocr", "data/test", "data/raw", "outputs/")


def build() -> Path:
    from app.ocr.engine import VIETOCR_SHA256
    if OUT.exists():
        shutil.rmtree(OUT)
    for src, dst in FILES.items():
        (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, OUT / dst)
    for src, dst in DIRS.items():
        shutil.copytree(ROOT / src, OUT / dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    w = ROOT / WEIGHTS
    if hashlib.sha256(w.read_bytes()).hexdigest() != VIETOCR_SHA256["vgg_transformer"]:
        raise SystemExit(f"{WEIGHTS} sai SHA-256")
    (OUT / WEIGHTS).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(w, OUT / WEIGHTS)
    # start.sh phải giữ xuống dòng LF (chạy trong Linux)
    sh = OUT / "start.sh"
    sh.write_bytes(sh.read_bytes().replace(b"\r\n", b"\n"))
    (OUT / ".gitattributes").write_text("*.pth filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n")
    files = [p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file()]
    bad = [f for f in files if any(x in f for x in FORBIDDEN)]
    if bad:
        raise SystemExit(f"Không được đưa lên Space: {bad}")
    size = sum((OUT / f).stat().st_size for f in files) / 1e6
    print(f"{len(files)} file, {size:.0f} MB -> {OUT}")
    return OUT


def push(repo_id: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy vn-docai-agent demo")
    print(f"Đã đẩy: https://huggingface.co/spaces/{repo_id}")
    print("Việc còn lại: Settings -> Variables and secrets -> New secret GEMINI_API_KEY")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", metavar="USER/SPACE")
    a = ap.parse_args()
    build()
    if a.push:
        push(a.push)


if __name__ == "__main__":
    main()
