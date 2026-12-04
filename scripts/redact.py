"""Che thông tin cá nhân (SĐT, số thẻ, tên người, mã QR...) trên ảnh hoá đơn thật.

Chế độ tương tác (mặc định): mở từng ảnh chưa xử lý trong data/raw/web/
    - Kéo chuột vẽ khung quanh vùng cần che, nhấn ENTER/SPACE để xác nhận từng khung
    - Vẽ xong tất cả: nhấn ESC để lưu và sang ảnh tiếp
    - Ảnh không có gì cần che: nhấn ESC ngay
    - Đóng giữa chừng: Ctrl+C (ảnh đã xử lý vẫn được lưu)
Toạ độ khung lưu vào data/redactions.json (commit được, không chứa thông tin cá nhân),
ảnh đã che ghi ra data/web/images/<id>.jpg — đây là ảnh dùng cho eval.

    python scripts/redact.py              # xử lý ảnh mới
    python scripts/redact.py --redo web_0003
    python scripts/redact.py --apply-only # chỉ áp lại khung đã lưu (vd. sau khi clone repo + có ảnh gốc)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "web"
OUT = ROOT / "data" / "web" / "images"
BOXES = ROOT / "data" / "redactions.json"
MANIFEST = ROOT / "data" / "web_manifest.csv"


def imread(path: Path) -> np.ndarray:  # cv2.imread không đọc được đường dẫn Unicode trên Windows
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def imwrite(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(path))


def apply_boxes(img: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
    out = img.copy()
    for x, y, w, h in boxes:
        roi = out[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        # pixel hoá rồi tô đặc -> không khôi phục được
        small = cv2.resize(roi, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
        out[y:y + h, x:x + w] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(out, (x, y), (x + w, y + h), (40, 40, 40), -1)
    return out


def select_boxes(img: np.ndarray, title: str) -> list[list[int]]:
    max_h, max_w = 950, 1600
    s = min(1.0, max_h / img.shape[0], max_w / img.shape[1])
    view = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
    rois = cv2.selectROIs(title, view, showCrosshair=False)
    cv2.destroyWindow(title)
    return [[int(v / s) for v in r] for r in (rois if len(rois) else [])]


def excluded_ids() -> set[str]:
    if not MANIFEST.exists():
        return set()
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f) if r["note"].startswith("OUT_OF_SCOPE")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply-only", action="store_true")
    ap.add_argument("--redo", nargs="*", default=[])
    args = ap.parse_args()

    boxes: dict[str, list] = json.loads(BOXES.read_text(encoding="utf-8")) if BOXES.exists() else {}
    skip = excluded_ids()
    images = sorted(p for p in RAW.glob("web_*.jpg") if p.stem not in skip)

    try:
        for p in images:
            rid = p.stem
            todo = rid not in boxes or rid in args.redo
            if args.apply_only and rid not in boxes:
                continue
            img = imread(p)
            if todo and not args.apply_only:
                print(f"{rid}: vẽ khung che, ENTER xác nhận từng khung, ESC khi xong")
                boxes[rid] = select_boxes(img, f"{rid} - ve khung, ENTER xac nhan, ESC xong")
                BOXES.write_text(json.dumps(boxes, indent=1), encoding="utf-8")
            imwrite(OUT / f"{rid}.jpg", apply_boxes(img, boxes.get(rid, [])))
            print(f"  {rid}: {len(boxes.get(rid, []))} vùng đã che -> {OUT / (rid + '.jpg')}")
    except KeyboardInterrupt:
        print("\nDừng. Các ảnh đã xử lý vẫn được lưu.")
    print(f"Ảnh web sẵn sàng cho eval: {len(list(OUT.glob('web_*.jpg')))}")


if __name__ == "__main__":
    main()
