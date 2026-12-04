"""Nhập ảnh hoá đơn thật lấy từ Internet vào bộ dữ liệu (nguồn "web").

Hai cách đưa ảnh vào:
  A) Thêm dòng vào data/web_sources.csv  (url ảnh trực tiếp, license, author, source_page, note)
  B) Lưu ảnh thủ công vào data/inbox/    (chuột phải -> Save image). Có thể ghi link trang gốc
     vào data/inbox/sources.txt theo dạng:  ten_file.jpg <TAB> https://trang-goc  [<TAB> license]

Mỗi ảnh được: chuyển sang JPG (xoay theo EXIF), loại trùng theo SHA-256, đặt tên web_0001.jpg...
lưu ở data/raw/web/ (KHÔNG commit), và ghi nguồn vào data/web_manifest.csv (được commit).
Ảnh license không rõ chỉ dùng để đánh giá nội bộ (public_ok = false), không đưa lên repo.

Dùng:  python scripts/import_web_images.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import shutil
import sys
import urllib.request
from datetime import date
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "web_sources.csv"
INBOX = ROOT / "data" / "inbox"
RAW_DIR = ROOT / "data" / "raw" / "web"
MANIFEST = ROOT / "data" / "web_manifest.csv"
FIELDS = ["id", "sha256", "origin", "license", "author", "source_page", "public_ok",
          "width", "height", "imported_at", "note"]
OPEN_LICENSES = ("cc0", "pdm", "public domain", "cc by 2.0", "cc by 3.0", "cc by 4.0",
                 "cc by-sa 2.0", "cc by-sa 3.0", "cc by-sa 4.0")
UA = {"User-Agent": "vn-docai-agent-dataset-builder/0.1 (research; non-commercial)"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_manifest(rows: list[dict]) -> None:
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def is_open(license_: str) -> bool:
    return license_.strip().lower() in OPEN_LICENSES


def to_jpeg(data: bytes) -> tuple[bytes, int, int]:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue(), img.width, img.height


def read_inbox_sources() -> dict[str, list[str]]:
    path = INBOX / "sources.txt"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split("\t")]
            if parts and parts[0] and not parts[0].startswith("#"):
                out[parts[0]] = parts[1:]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INBOX.mkdir(parents=True, exist_ok=True)
    rows = load_manifest()
    seen_hash = {r["sha256"] for r in rows}
    seen_origin = {r["origin"] for r in rows}
    next_id = max([int(r["id"].split("_")[1]) for r in rows] + [0]) + 1
    added = skipped = failed = 0

    def add(data: bytes, origin: str, license_: str, author: str, page: str, note: str) -> None:
        nonlocal next_id, added, skipped
        try:
            jpg, w, h = to_jpeg(data)
        except Exception as e:  # noqa: BLE001
            print(f"  ! không đọc được ảnh {origin}: {e}")
            return
        digest = hashlib.sha256(jpg).hexdigest()
        if digest in seen_hash:
            skipped += 1
            return
        rid = f"web_{next_id:04d}"
        next_id += 1
        (RAW_DIR / f"{rid}.jpg").write_bytes(jpg)
        rows.append({"id": rid, "sha256": digest, "origin": origin, "license": license_ or "unknown",
                     "author": author, "source_page": page, "public_ok": str(is_open(license_)).lower(),
                     "width": w, "height": h, "imported_at": date.today().isoformat(), "note": note})
        seen_hash.add(digest)
        seen_origin.add(origin)
        added += 1
        print(f"  + {rid}  ({license_ or 'unknown'})  {origin[:80]}")

    # --- A) link trong web_sources.csv
    if SOURCES.exists():
        with open(SOURCES, encoding="utf-8", newline="") as f:
            for src in csv.DictReader(f):
                url = (src.get("url") or "").strip()
                if not url or url.startswith("#") or url in seen_origin:
                    continue
                try:
                    req = urllib.request.Request(url, headers=UA)
                    data = urllib.request.urlopen(req, timeout=60).read()
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"  ! tải lỗi {url[:80]}: {e}")
                    continue
                add(data, url, src.get("license", ""), src.get("author", ""),
                    src.get("source_page", ""), src.get("note", ""))

    # --- B) ảnh lưu tay trong data/inbox/
    meta = read_inbox_sources()
    done_dir = INBOX / "_imported"
    for p in sorted(INBOX.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        page, license_ = (meta.get(p.name, []) + ["", ""])[:2]
        add(p.read_bytes(), f"inbox:{p.name}", license_, "", page, "lưu thủ công")
        done_dir.mkdir(exist_ok=True)
        shutil.move(str(p), done_dir / p.name)

    save_manifest(rows)
    print(f"Xong: thêm {added}, trùng {skipped}, lỗi {failed}. Tổng ảnh web: {len(rows)} -> {RAW_DIR}")
    print("Bước tiếp: che thông tin cá nhân bằng  python scripts/redact.py")


if __name__ == "__main__":
    main()
