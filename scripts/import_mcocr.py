"""Nhập ảnh hoá đơn THẬT từ bộ MC-OCR 2021 (RIVF 2021, ảnh chụp điện thoại, chủ yếu siêu thị).

Nguồn (bản sao trên Hugging Face, trang gốc rivf2021-mc-ocr.vietnlp.com đã ngừng hoạt động):
  - nhãn  : huggingface.co/datasets/tqhuyen/MC_OCR2021        (mcocr_train_df.csv)
  - ảnh   : huggingface.co/datasets/wuiynosuy/Bill_dataset_vietnamese
License không ghi rõ (dataset phát hành cho nghiên cứu) -> CHỈ dùng đánh giá ở máy cá nhân,
không commit ảnh/nhãn, không đưa vào demo công khai. Ghi nguồn khi trích dẫn số liệu.

Nhãn MC-OCR chỉ có SELLER / ADDRESS / TIMESTAMP / TOTAL_COST -> nhãn MỘT PHẦN:
merchant, date, total (khai báo trong _meta.annotated_fields; eval bỏ qua các trường khác).
Chỉ chọn ảnh có nhãn không mơ hồ: đúng 1 SELLER, ngày đọc được, mọi số TOTAL_COST cùng 1 giá trị.

    python scripts/import_mcocr.py --n 150 --seed 2026
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.normalize import normalize_text, parse_date, parse_vnd  # noqa: E402

MAX_PER_MERCHANT = 12  # MC-OCR lệch nặng (2 cửa hàng chiếm 2/3) -> giới hạn để tập đánh giá đa dạng
BAD_MERCHANT = {"giảm giá", "tổng tiền", "hoá đơn", "hóa đơn", "khách hàng"}


def clean_merchant(text: str) -> str | None:
    """'Cửa hang: INDOCHINA PLAZA' -> 'INDOCHINA PLAZA'; nhãn rác ('TÊN ĐẠI LÝ:', 'Giảm giá') -> None."""
    t = text.strip()
    if ":" in t:
        t = t.split(":", 1)[1].strip()
    if len(t) < 3 or normalize_text(t) in BAD_MERCHANT or not re.search(r"[^\W\d_]", t):
        return None
    return t

ANNOT_URL = "https://huggingface.co/datasets/tqhuyen/MC_OCR2021/resolve/main/mcocr_train_df.csv"
IMAGE_URL = "https://huggingface.co/datasets/wuiynosuy/Bill_dataset_vietnamese/resolve/main/{img_id}"
OUT = ROOT / "data" / "mcocr"
MANIFEST = ROOT / "data" / "mcocr_manifest.csv"
FIXES = ROOT / "data" / "mcocr_label_fixes.json"
CACHE = ROOT / ".cache" / "mcocr_train_df.csv"
UA = {"User-Agent": "vn-docai-agent-dataset-builder/0.1 (research; non-commercial)"}


def fetch(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


def parse_row(r: dict) -> dict | None:
    """Trả về nhãn một phần nếu nhãn gốc rõ ràng, ngược lại None."""
    texts = r["anno_texts"].split("|||")
    labels = r["anno_labels"].split("|||")
    if len(texts) != len(labels):
        return None
    sellers = [t.strip() for t, l in zip(texts, labels) if l == "SELLER" and t.strip()]
    if len(sellers) != 1:
        return None
    merchant = clean_merchant(sellers[0])  # None -> ảnh vẫn dùng được, chỉ không chấm merchant

    day = None
    for t, l in zip(texts, labels):
        if l == "TIMESTAMP":
            try:
                day = parse_date(t)
            except ValueError:
                continue
            if day:
                break
    if not day or not (date(2018, 1, 1) <= day <= date(2021, 12, 31)):
        return None

    totals = set()
    for t, l in zip(texts, labels):
        if l == "TOTAL_COST":
            try:
                v = parse_vnd(t)
            except ValueError:
                continue  # dòng chữ "Tổng tiền:" -> bỏ qua
            if v and v > 0:
                totals.add(v)
    if len(totals) != 1:
        return None
    return {"merchant": merchant, "date": day.isoformat(), "total": totals.pop()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(fetch(ANNOT_URL))
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(io.StringIO(CACHE.read_text(encoding="utf-8"))))

    cands = []
    for r in rows:
        lab = parse_row(r)
        if lab:
            cands.append((r["img_id"], float(r["anno_image_quality"]), lab))
    print(f"MC-OCR: {len(rows)} ảnh, {len(cands)} ảnh có nhãn rõ ràng")

    # phân tầng theo chất lượng ảnh (3 nhóm) để có cả ảnh rõ lẫn ảnh mờ
    cands.sort(key=lambda c: (c[1], c[0]))
    rng = random.Random(a.seed)
    k = len(cands) // 3
    tiers = [cands[:k], cands[k:2 * k], cands[2 * k:]]
    chosen, per_merchant = [], Counter()
    for i, tier in enumerate(tiers):
        quota = a.n // 3 + (1 if i < a.n % 3 else 0)
        pool = tier[:]
        rng.shuffle(pool)
        taken = 0
        for c in pool:
            key = normalize_text(c[2]["merchant"] or c[0], strip_accents=True)
            if taken == quota or per_merchant[key] >= MAX_PER_MERCHANT:
                continue
            chosen.append(c)
            per_merchant[key] += 1
            taken += 1
    # vòng bù: tầng nào thiếu (do giới hạn mỗi cửa hàng) thì lấy thêm từ phần còn lại
    rest = [c for c in cands if c not in chosen]
    rng.shuffle(rest)
    for c in rest:
        key = normalize_text(c[2]["merchant"] or c[0], strip_accents=True)
        if len(chosen) >= a.n:
            break
        if per_merchant[key] < MAX_PER_MERCHANT:
            chosen.append(c)
            per_merchant[key] += 1

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    # nhãn gốc sai đã kiểm tra tận mắt -> sửa (data/mcocr_label_fixes.json, có ghi lý do từng ca)
    fixes = {k: v for k, v in json.loads(FIXES.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    manifest, failed = [], 0
    for n, (img_id, quality, lab) in enumerate(sorted(chosen), 1):
        rid = "mcocr_" + Path(img_id).stem.replace("mcocr_public_", "").replace("mcocr_", "")
        img_path = OUT / "images" / f"{rid}.jpg"
        if not img_path.exists():
            try:
                img_path.write_bytes(fetch(IMAGE_URL.format(img_id=img_id)))
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"  ! {img_id}: {e}")
                continue
        fields = ["date", "total"] + (["merchant"] if lab["merchant"] else [])
        fix = fixes.get(rid, {})
        lab = {**lab, **{k: v for k, v in fix.items() if k != "reason"}}
        label = dict(lab, _meta={"annotated_fields": fields, "source": "MC-OCR 2021",
                                 "original_id": img_id, "image_quality": round(quality, 4)})
        (OUT / "labels" / f"{rid}.json").write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
        tier = "low" if quality < tiers[1][0][1] else ("mid" if quality < tiers[2][0][1] else "high")
        manifest.append({"id": rid, "original_id": img_id, "image_quality": round(quality, 4), "quality_tier": tier,
                         "license": "unknown (MC-OCR 2021, research use)", "public_ok": "false",
                         "note": f"label fixed: {fix['reason']}" if fix else ""})
        if n % 25 == 0:
            print(f"  {n}/{len(chosen)}")

    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"Xong: {len(manifest)} ảnh thật -> {OUT}  (lỗi tải: {failed})")
    print("Bước tiếp: python scripts/split_dataset.py")


if __name__ == "__main__":
    main()
