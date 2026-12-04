"""Sinh bộ hoá đơn tổng hợp tiếng Việt: ảnh giống chụp điện thoại + nhãn JSON chuẩn.

Dùng:
    python scripts/synth_receipts.py --n 200 --seed 42
    python scripts/synth_receipts.py --n 6 --out data/samples/synth --save-clean   # xem thử

Đầu ra (mặc định data/synth/):
    images/synth_0001.jpg   ảnh đã biến dạng (input cho model)
    labels/synth_0001.json  nhãn vàng theo schema trích xuất
    clean/synth_0001.png    (tuỳ chọn) bản in sạch, để debug
    manifest.csv            cửa hàng, loại, bố cục, mức khó, tham số biến dạng
Cùng --seed thì luôn ra cùng một bộ dữ liệu.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datagen.augment import augment  # noqa: E402
from datagen.receipt import build_merchants, sample_receipt  # noqa: E402
from datagen.render import render_receipt  # noqa: E402

LEVEL_WEIGHTS = {"easy": 0.3, "medium": 0.45, "hard": 0.25}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synth")
    ap.add_argument("--prefix", default="synth")
    ap.add_argument("--save-clean", action="store_true", help="lưu thêm bản in sạch (PNG)")
    args = ap.parse_args()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    for sub in ("images", "labels") + (("clean",) if args.save_clean else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # cửa hàng và tần suất ghé (vài quán quen xuất hiện nhiều — hữu ích cho Q&A tuần 4)
    world = random.Random(args.seed)
    merchants = build_merchants(world)
    weights = [1 / (rank + 1) ** 0.6 for rank in range(len(merchants))]
    world.shuffle(weights)

    rows = []
    for i in range(1, args.n + 1):
        rid = f"{args.prefix}_{i:04d}"
        rng = random.Random(args.seed * 1_000_003 + i)
        nrng = np.random.default_rng(args.seed * 1_000_003 + i)

        receipt = sample_receipt(rng, rid, merchants, weights)
        clean = render_receipt(receipt, rng)
        level = rng.choices(list(LEVEL_WEIGHTS), weights=list(LEVEL_WEIGHTS.values()))[0]
        photo, aug = augment(clean, nrng, level, thermal=receipt.merchant.style["ink"] == "thermal")

        photo.save(out / "images" / f"{rid}.jpg", quality=aug["jpeg_quality"])
        if args.save_clean:
            clean.save(out / "clean" / f"{rid}.png")
        (out / "labels" / f"{rid}.json").write_text(
            json.dumps(receipt.label, ensure_ascii=False, indent=2), encoding="utf-8")

        st = receipt.merchant.style
        rows.append({
            "id": rid, "source": "synthetic", "merchant": receipt.merchant.name,
            "store_type": receipt.merchant.store_type, "n_items": len(receipt.label["items"]),
            "item_layout": st["item_layout"], "font": st["font"], "date_format": st["date_format"],
            **aug,
        })
        if i % 25 == 0 or i == args.n:
            print(f"  {i}/{args.n}")

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Xong: {args.n} hoá đơn -> {out}")


if __name__ == "__main__":
    main()
