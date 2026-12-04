"""Chia dev/test cố định (70/30) và ghi ra data/dev/ids.txt, data/test/ids.txt.

- synth: chia phân tầng theo (loại cửa hàng × mức khó) bằng seed cố định -> tập test cân bằng.
- web/real/mcocr: gán theo hash(seed + id). Ảnh đã có KHÔNG BAO GIỜ đổi tập khi thêm ảnh mới,
  nên tập test luôn ổn định. Ảnh đánh dấu OUT_OF_SCOPE bị loại.

QUY TẮC: chỉ chỉnh prompt trên dev. Test chỉ chạy khi báo cáo kết quả.

    python scripts/split_dataset.py            # chạy lại an toàn: kết quả y hệt
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 2026
TEST_RATIO = 0.3


def stable_is_test(rid: str) -> bool:
    h = int(hashlib.sha256(f"{SEED}:{rid}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < TEST_RATIO


def split_synth() -> tuple[list[str], list[str], dict]:
    manifest = DATA / "synth" / "manifest.csv"
    if not manifest.exists():
        sys.exit("Chưa có data/synth/ — chạy trước: python scripts/synth_receipts.py --n 200 --seed 42")
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    strata = defaultdict(list)
    for r in rows:
        strata[(r["store_type"], r["level"])].append(r["id"])
    rng = random.Random(SEED)
    dev, test = [], []
    # làm tròn theo tầng có thể lệch tổng; phân bổ phần dư theo thứ tự cố định để tổng test = round(N*ratio)
    target = round(len(rows) * TEST_RATIO)
    quotas = {k: len(v) * TEST_RATIO for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True)[: target - sum(alloc.values())]:
        alloc[k] += 1
    for k in sorted(strata):
        ids = sorted(strata[k])
        rng.shuffle(ids)
        test += ids[: alloc[k]]
        dev += ids[alloc[k]:]
    meta = {r["id"]: (r["store_type"], r["level"]) for r in rows}
    return dev, test, meta


def split_manifest(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        return [], []
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r.get("note", "").startswith("OUT_OF_SCOPE")]
    dev = [r["id"] for r in rows if not stable_is_test(r["id"])]
    test = [r["id"] for r in rows if stable_is_test(r["id"])]
    return dev, test


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    s_dev, s_test, meta = split_synth()
    w_dev, w_test = split_manifest(DATA / "web_manifest.csv")
    r_dev, r_test = split_manifest(DATA / "real_manifest.csv")
    m_dev, m_test = split_manifest(DATA / "mcocr_manifest.csv")

    splits = {"dev": sorted(s_dev + w_dev + r_dev + m_dev), "test": sorted(s_test + w_test + r_test + m_test)}
    assert not set(splits["dev"]) & set(splits["test"]), "dev và test bị trùng!"
    for name, ids in splits.items():
        (DATA / name).mkdir(exist_ok=True)
        (DATA / name / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    summary = {"seed": SEED, "test_ratio": TEST_RATIO}
    for name, ids in splits.items():
        summary[name] = {
            "total": len(ids),
            "by_source": dict(Counter(i.split("_")[0] for i in ids)),
            "synth_by_store_type": dict(Counter(meta[i][0] for i in ids if i in meta)),
            "synth_by_level": dict(Counter(meta[i][1] for i in ids if i in meta)),
        }
    (DATA / "splits.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
