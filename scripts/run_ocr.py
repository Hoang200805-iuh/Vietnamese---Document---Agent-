"""Chạy OCR cho một split, lưu văn bản ra outputs/ocr/<id>.txt (để đọc/so sánh) và cache JSON.

    python scripts/run_ocr.py --split dev --limit 10
    python scripts/run_ocr.py --split test               # chạy trước cho baseline A và C
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from app.dataset import load_split  # noqa: E402
from app.ocr.engine import OCREngine  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--source", choices=["synth", "web", "mcocr"])
    ap.add_argument("--limit", type=int, help="lấy N ảnh, chia đều giữa các nguồn")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "ocr")
    a = ap.parse_args()

    samples = load_split(a.split, a.source)
    if a.limit:
        by_src: dict[str, list] = {}
        for s in samples:
            by_src.setdefault(s.source, []).append(s)
        # lấy lần lượt từng nguồn (round-robin) cho tới đủ N ảnh
        groups, samples = [list(g) for g in by_src.values()], []
        while len(samples) < a.limit and any(groups):
            for g in groups:
                if g and len(samples) < a.limit:
                    samples.append(g.pop(0))

    a.out.mkdir(parents=True, exist_ok=True)
    ocr = OCREngine()
    ocr.det, ocr.rec  # nạp model trước để không tính vào thời gian ảnh đầu tiên  # noqa: B018
    times, cached = [], 0
    for i, s in enumerate(samples, 1):
        t = time.perf_counter()
        r = ocr.run(s.image_path)
        dt = time.perf_counter() - t
        cached += r.cached
        if not r.cached:
            times.append(r.timings)
        (a.out / f"{s.id}.txt").write_text(r.text, encoding="utf-8")
        print(f"[{i}/{len(samples)}] {s.id:<20} {len(r.lines):>3} dòng  góc {r.angle:>6}°  "
              f"{'(cache)' if r.cached else f'{dt:.2f}s'}")

    if times:
        def stat(k: str) -> str:
            v = [t[k] for t in times]
            return f"{k}: TB {statistics.mean(v):.2f}s, p50 {statistics.median(v):.2f}s, max {max(v):.2f}s"
        print("\n" + "\n".join(stat(k) for k in ("detect", "recognize", "total")))
    print(f"Xong {len(samples)} ảnh ({cached} lấy từ cache) -> {a.out}")


if __name__ == "__main__":
    main()
