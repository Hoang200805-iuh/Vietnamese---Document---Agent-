"""Công cụ gán nhãn cho ảnh thật (web_*, real_*).

    python scripts/labels.py new web_0003        # tạo file nhãn nháp (mở ra sửa tay)
    python scripts/labels.py new web_0003 --from outputs/vlm/web_0003.json   # nháp từ output model (tuần 2+)
    python scripts/labels.py check               # kiểm tra mọi nhãn: đúng schema + báo lỗi logic số học
    python scripts/labels.py todo                # liệt kê ảnh thật chưa có nhãn

Quy ước gán nhãn: xem data/README.md, mục "Quy ước gán nhãn".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dataset import SOURCE_DIRS, sample_from_id  # noqa: E402
from app.schemas import Receipt  # noqa: E402

TEMPLATE = {
    "merchant": None, "date": None,
    "items": [{"name": "", "qty": 1, "unit_price": None, "line_total": 0}],
    "subtotal": None, "discount": 0, "total": None, "payment_method": None, "category": None,
}


def cmd_new(rid: str, from_path: Path | None, force: bool) -> None:
    s = sample_from_id(rid)
    if not s.image_path.exists():
        sys.exit(f"Không thấy ảnh {s.image_path} (đã chạy import_web_images.py và redact.py chưa?)")
    if s.label_path.exists() and not force:
        sys.exit(f"{s.label_path} đã tồn tại (dùng --force để ghi đè)")
    data = TEMPLATE
    if from_path:
        data = Receipt.model_validate(json.loads(from_path.read_text(encoding="utf-8"))).model_dump(mode="json")
    s.label_path.parent.mkdir(parents=True, exist_ok=True)
    s.label_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã tạo {s.label_path} — mở cạnh ảnh {s.image_path} để sửa.")


def cmd_check() -> int:
    n = bad = warn = 0
    for source, base in SOURCE_DIRS.items():
        for p in sorted((base / "labels").glob("*.json")):
            n += 1
            try:
                r = sample_from_id(p.stem).load_label()  # bỏ khối _meta của nhãn một phần
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"✗ {p.stem}: {e}".splitlines()[0])
                continue
            errs = r.consistency_errors()
            if errs and source != "synth":
                # ảnh thật có thể sai số thật (hoá đơn in sai) -> chỉ cảnh báo, người gán nhãn tự xác nhận
                warn += 1
                print(f"! {p.stem}: " + " | ".join(errs))
            elif errs:
                bad += 1
                print(f"✗ {p.stem}: " + " | ".join(errs))
    print(f"{n} nhãn: {n - bad} hợp lệ, {bad} lỗi, {warn} cảnh báo logic")
    return 1 if bad else 0


def cmd_todo() -> None:
    for source in ("web", "real", "mcocr"):
        imgs = sorted((SOURCE_DIRS[source] / "images").glob("*.jpg"))
        missing = [p.stem for p in imgs if not sample_from_id(p.stem).has_label]
        print(f"{source}: {len(imgs)} ảnh, thiếu nhãn {len(missing)}: {' '.join(missing) or '-'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_new = sub.add_parser("new")
    p_new.add_argument("id")
    p_new.add_argument("--from", dest="from_path", type=Path)
    p_new.add_argument("--force", action="store_true")
    sub.add_parser("check")
    sub.add_parser("todo")
    a = ap.parse_args()
    if a.cmd == "new":
        cmd_new(a.id, a.from_path, a.force)
    elif a.cmd == "check":
        sys.exit(cmd_check())
    else:
        cmd_todo()


if __name__ == "__main__":
    main()
