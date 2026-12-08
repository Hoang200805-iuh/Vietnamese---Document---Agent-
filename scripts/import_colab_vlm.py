"""Nhập kết quả Baseline B chạy trên Colab (vlm-hf-results.zip) vào outputs/preds/vlm-hf/ rồi chấm điểm.

    python scripts/import_colab_vlm.py ~/Downloads/vlm-hf-results.zip
    python scripts/report_baselines.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "outputs" / "preds" / "vlm-hf"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    merged = {"_timings.json": {}, "_meta.json": {}}
    for name in merged:
        p = DEST / name
        if p.exists():
            merged[name] = json.loads(p.read_text(encoding="utf-8"))
    n = 0
    with zipfile.ZipFile(a.zip) as z:
        for info in z.infolist():
            fname = Path(info.filename).name
            # chỉ nhận file kết quả phẳng, tên an toàn (không giải nén đường dẫn tuỳ ý từ zip)
            if info.is_dir() or not fname.endswith(".json") or fname != Path(fname).name:
                continue
            data = z.read(info)
            if fname in merged:
                merged[fname].update(json.loads(data))
            elif fname.split("_", 1)[0] in ("synth", "mcocr", "web", "real"):
                (DEST / fname).write_bytes(data)
                n += 1
    for name, d in merged.items():
        (DEST / name).write_text(json.dumps(d, indent=1), encoding="utf-8")
    devices = {m.get("device") for m in merged["_meta.json"].values()}
    models = {m.get("model") for m in merged["_meta.json"].values()}
    print(f"Đã nhập {n} dự đoán vào {DEST}\nGPU: {devices}\nModel: {models}")
    print("Tiếp: python scripts/report_baselines.py --split test")


if __name__ == "__main__":
    main()
