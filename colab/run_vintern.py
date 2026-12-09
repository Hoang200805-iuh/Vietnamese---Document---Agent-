"""Chạy Vintern-1B-v3.5 (ảnh -> JSON hoá đơn) theo lô trên Colab GPU, ghi cache .cache/vintern/.

    python colab/run_vintern.py --split dev            # chọn cấu hình / so sánh trên dev
    python colab/run_vintern.py --split test           # chỉ chấm ở máy SAU khi đã xem dev

Khoá cache không phụ thuộc máy (hash ảnh + prompt + cấu hình) -> mang .cache/vintern/ về máy dev, chấm bằng
scripts/run_baseline.py --method vintern (lấy từ cache, không cần GPU). Bị ngắt: chạy lại, ảnh đã xong được bỏ qua.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from app.baselines.vintern import VinternExtractor
    ids = (ROOT / "data" / a.split / "ids.txt").read_text(encoding="utf-8").split()
    paths = [ROOT / "data" / rid.split("_", 1)[0] / "images" / f"{rid}.jpg" for rid in ids]
    paths = [p for p in paths if p.exists()][: a.limit]
    ex = VinternExtractor()
    print(f"{ex.model} | {a.split}: {len(paths)} ảnh | lô {a.batch}", flush=True)
    t = time.time()
    n = ex.run_batch(paths, a.batch)
    print(f"xong {n} ảnh mới trong {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
