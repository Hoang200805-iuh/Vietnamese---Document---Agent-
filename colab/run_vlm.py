"""Chạy Baseline B (ảnh -> Qwen2.5-VL-3B qua transformers) trên Colab/Kaggle, ghi dự đoán + latency + token.

Dùng trong colab/vlm_baseline_b.ipynb (gói sẵn bởi scripts/pack_colab_vlm.py). Chạy tiếp được:
ảnh nào đã có file dự đoán trong --out thì bỏ qua, nên Colab ngắt giữa chừng cứ chạy lại cell.

    python colab/run_vlm.py --split test --out /content/drive/MyDrive/vn-docai/vlm-hf
    python colab/run_vlm.py --split dev  --out ... --quant none --dtype float16

Đầu ra (giống hệt định dạng scripts/run_baseline.py để chấm điểm ở máy local):
    <out>/<id>.json      dự đoán (đã qua coerce_receipt + Receipt; hỏng thì lưu nguyên để eval tính là lỗi)
    <out>/_timings.json  giây xử lý từng ảnh (chỉ thời gian model, không tính nạp model)
    <out>/_meta.json     token vào/ra, output gốc có đúng schema không, thiết bị
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.baselines.vlm_hf import HFVLMExtractor  # noqa: E402
from app.schemas import Receipt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", default="none", choices=["none", "nf4"])
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    import torch
    ids = (ROOT / "data" / a.split / "ids.txt").read_text(encoding="utf-8").split()[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    tp, mp = a.out / "_timings.json", a.out / "_meta.json"
    timings = json.loads(tp.read_text()) if tp.exists() else {}
    metas = json.loads(mp.read_text()) if mp.exists() else {}
    todo = [i for i in ids if not (a.out / f"{i}.json").exists()]
    print(f"{a.split}: {len(ids)} ảnh, đã xong {len(ids) - len(todo)}, còn {len(todo)}")
    if not todo:
        return

    ex = HFVLMExtractor(quant=a.quant, dtype=a.dtype)
    gpu = torch.cuda.get_device_name(0)
    print(f"Model: {ex.model} | GPU: {gpu}")
    t0 = time.time()
    for n, rid in enumerate(todo, 1):
        img = next((ROOT / "data").glob(f"*/images/{rid}.jpg"))
        pred, meta = ex.extract(img)
        try:
            pred = Receipt.model_validate(pred).model_dump(mode="json")
        except Exception:  # noqa: BLE001 — sai schema: lưu nguyên để eval tính là output hỏng
            pass
        (a.out / f"{rid}.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
        timings[rid] = meta["latency"]
        metas[rid] = {"in_tokens": meta["in_tokens"], "out_tokens": meta["out_tokens"],
                      "raw_schema_ok": meta["raw_schema_ok"], "device": gpu, "model": ex.model}
        # ghi sau mỗi ảnh: Colab ngắt lúc nào cũng không mất kết quả
        tp.write_text(json.dumps(timings, indent=1))
        mp.write_text(json.dumps(metas, indent=1))
        eta = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"  {n}/{len(todo)} {rid}: {meta['latency']:.1f}s, {meta['out_tokens']} token ra | còn ~{eta:.0f} phút",
              flush=True)
    print("Xong:", a.out)


if __name__ == "__main__":
    main()
