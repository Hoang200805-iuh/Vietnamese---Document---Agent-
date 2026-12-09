"""Tạo bộ dữ liệu SFT (văn bản OCR -> JSON hoá đơn) để fine-tune Qwen trích xuất (hướng 2).

Nguyên tắc chống rò rỉ (test bị khoá, dev chỉ để chọn checkpoint):
  - Hoá đơn sinh bằng seed KHÁC seed 42 của bộ dev/test.
  - Dùng bộ TÊN CỬA HÀNG RIÊNG cho train (TRAIN_MERCHANTS), không trùng 24 cửa hàng của dev/test
    -> điểm synthetic test đo được khả năng tổng quát sang cửa hàng mới, không phải học thuộc tên.
  - Loại mẫu có chữ ký (merchant, date, total, tên món) trùng bất kỳ nhãn dev/test nào.
Đầu vào model = văn bản do CHÍNH pipeline OCR của dự án đọc từ ảnh đã biến dạng (PaddleOCR + VietOCR),
để nhiễu lúc train khớp nhiễu lúc chạy thật. Prompt/schema giống hệt OllamaExtractor (SYSTEM_TEXT,
thứ tự trường như StrictReceipt) -> model học đúng định dạng nó sẽ phải sinh.

~15% mẫu là "tự sửa lỗi": một bản dự đoán bị làm hỏng có kiểm soát (sai chữ số, thiếu dòng, lấy nhầm
subtotal làm total, quên giảm giá) + lỗi do validate_receipt thật phát hiện -> đáp án là nhãn vàng.
Dạy model dùng phản hồi của vòng retry thay vì đoán mò (ở hướng 1, retry làm hỏng 3 hoá đơn).

    python scripts/build_sft_data.py --n 3000 --seed 777 --workers 3
    python scripts/build_sft_data.py --n 12 --seed 777 --out outputs/sft_smoke   # thử nhanh

Đầu ra (gitignore): <out>/sft.jsonl  mỗi dòng {id, source, level, messages:[system,user,assistant]}
Ảnh tạm bị xoá sau khi OCR (sinh lại được bằng seed) trừ khi --keep-images.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = ["merchant", "date", "items", "subtotal", "discount", "total", "payment_method", "category"]
ITEM_FIELDS = ["name", "qty", "unit_price", "line_total"]

# Cửa hàng CHỈ dùng cho train — không trùng datagen.catalog.MERCHANT_NAMES (dev/test).
TRAIN_MERCHANTS = {
    "cafe": [
        "Cà Phê Hoa Sữa", "Cafe Bên Hồ", "Cà Phê Trứng Phố Huế", "Tiệm Cà Phê Lam Chiều", "Cà Phê Đen Đá 1975",
        "Cafe Nắng Sớm", "Cà Phê Vườn Xanh", "Nhà Cà Phê Gác Mái", "Cà Phê Cốc Thủy Tinh", "Cafe Đông Du",
        "Cà Phê Ông Bầu Nhỏ", "Trà Sữa & Cafe Mây Mây",
    ],
    "restaurant": [
        "Phở Gánh Hàng Chiếu", "Cơm Gà Hội An Bà Buội", "Bánh Xèo Mười Xiềm", "Quán Nướng Than Hồng",
        "Lẩu Dê Bảy Mập", "Bún Riêu Cua Cô Ba", "Nhà Hàng Sen Vàng", "Cơm Niêu Thiên Lý", "Mì Quảng Ếch Bếp Trang",
        "Quán Nhậu Sông Quê", "Bún Đậu Mắm Tôm Ngõ Nhỏ", "Gỏi Cuốn Cô Út",
    ],
    "supermarket": [
        "Siêu Thị Phương Nam", "Mart Tân Định", "Siêu Thị Hoàng Gia Mini", "Chợ Tốt Xanh Gò Vấp",
        "Siêu Thị Hạnh Phúc", "Big Mart Hưng Thịnh", "Siêu Thị Nhà Mình",
    ],
    "convenience": [
        "Cửa Hàng Tiện Lợi Ánh Dương", "Tiện Lợi 365 Kim Liên", "Minimart Phố Mới", "Cửa Hàng 24/7 Cầu Giấy",
        "Tạp Hoá Cô Năm",
    ],
}


def ordered(label: dict) -> dict:
    """Nhãn -> dict theo đúng thứ tự trường của StrictReceipt (model sinh theo thứ tự này)."""
    out = {k: label.get(k) for k in FIELDS}
    out["items"] = [{k: it.get(k) for k in ITEM_FIELDS} for it in (label.get("items") or [])]
    if out["discount"] is None:
        out["discount"] = 0
    return out


def signature(label: dict) -> tuple:
    names = tuple(sorted((it.get("name") or "").lower() for it in label.get("items") or []))
    return ((label.get("merchant") or "").lower(), label.get("date"), label.get("total"), names)


def heldout_signatures() -> tuple[set, set]:
    sigs, merchants = set(), set()
    for split in ("dev", "test"):
        for rid in (ROOT / "data" / split / "ids.txt").read_text(encoding="utf-8").split():
            for d in ("synth", "mcocr"):
                p = ROOT / "data" / d / "labels" / f"{rid}.json"
                if p.exists():
                    lab = json.loads(p.read_text(encoding="utf-8"))
                    sigs.add(signature(lab))
                    if lab.get("merchant"):
                        merchants.add(lab["merchant"].lower())
    return sigs, merchants


# ----------------------------------------------------------------------------- recoverability
def recoverability(ocr_text: str, label: dict) -> tuple[float, float]:
    """(tỉ lệ số tiền vàng có mặt trong OCR, độ giống trung bình tên món với OCR).

    Ảnh 'hard' có thể khiến OCR mất hẳn thông tin. Train model sinh nhãn vàng mà văn bản không chứa
    = dạy nó BỊA (học thuộc menu của bộ sinh) -> lọc bỏ các mẫu đó."""
    import re

    from rapidfuzz import fuzz
    nums = {re.sub(r"[.,]", "", m) for m in re.findall(r"\d[\d.,]*\d|\d", ocr_text)}
    nums |= {n[:-2] for n in nums if n.endswith("00") and len(n) > 4}  # "16,200.00" -> 1620000 -> 16200
    money = [v for v in [label.get("total"), label.get("subtotal")] +
             [it.get("line_total") for it in label.get("items") or []] if v]
    m_rate = sum(str(int(v)) in nums for v in money) / len(money) if money else 1.0
    low = ocr_text.lower()
    names = [it["name"] for it in label.get("items") or [] if it.get("name")]
    n_sim = sum(fuzz.partial_ratio(n.lower(), low) for n in names) / 100 / len(names) if names else 1.0
    return round(m_rate, 3), round(n_sim, 3)


# ----------------------------------------------------------------------------- self-correction
def corrupt(gold: dict, rng: random.Random) -> tuple[dict, str] | None:
    """Làm hỏng có kiểm soát một trường mà validator có thể phát hiện. None nếu không áp dụng được."""
    p = copy.deepcopy(gold)
    items = p["items"]
    kinds = ["digit_line", "drop_item", "digit_total"]
    if p.get("subtotal") and p.get("discount"):
        kinds += ["subtotal_as_total", "forgot_discount"]
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "digit_line" and items:
            it = rng.choice(items)
            if it.get("line_total"):
                it["line_total"] = _flip_digit(it["line_total"], rng)
                return p, kind
        if kind == "drop_item" and len(items) >= 2:
            items.pop(rng.randrange(len(items)))
            return p, kind
        if kind == "digit_total" and p.get("total"):
            p["total"] = _flip_digit(p["total"], rng)
            return p, kind
        if kind == "subtotal_as_total":
            p["total"] = p["subtotal"]
            return p, kind
        if kind == "forgot_discount":
            p["discount"] = 0
            return p, kind
    return None


def _flip_digit(n: int, rng: random.Random) -> int:
    s = list(str(n))
    nz = [i for i, c in enumerate(s) if c != "0"] or [0]  # đổi chữ số có nghĩa (OCR nhầm 3<->8, 1<->7...)
    i = rng.choice(nz[: max(1, len(nz))])
    s[i] = rng.choice([c for c in "0123456789" if c != s[i] and not (i == 0 and c == "0")])
    return int("".join(s))


def make_messages(ocr_text: str, target: dict, feedback: tuple[dict, list[str]] | None = None) -> list[dict]:
    from app.agents.extractor import RETRY_TEXT, SYSTEM_TEXT
    user = f"Văn bản OCR của hoá đơn:\n<<<\n{ocr_text}\n>>>"  # giống hệt OllamaExtractor.extract
    if feedback:
        prev, errors = feedback
        user += "\n\n" + RETRY_TEXT.format(prev=json.dumps(prev, ensure_ascii=False),
                                           errors="\n".join(f"- {e}" for e in errors))
    return [{"role": "system", "content": SYSTEM_TEXT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]


# ----------------------------------------------------------------------------- worker
_OCR = None


def _init_worker(threads: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    import torch  # noqa: F401  (torch trước paddle — tránh segfault trên Windows)
    torch.set_num_threads(threads)
    global _OCR
    from app.ocr.engine import OCREngine
    _OCR = OCREngine()


def _job(args: tuple) -> dict:
    i, seed, prefix, img_dir, keep = args
    import numpy as np

    from datagen import catalog as C
    from datagen.augment import augment
    from datagen.receipt import build_merchants, sample_receipt
    from datagen.render import render_receipt

    C.MERCHANT_NAMES = TRAIN_MERCHANTS
    world = random.Random(seed)
    merchants = build_merchants(world)
    weights = [1 / (rank + 1) ** 0.6 for rank in range(len(merchants))]
    world.shuffle(weights)

    rid = f"{prefix}_{i:05d}"
    rng = random.Random(seed * 1_000_003 + i)
    nrng = np.random.default_rng(seed * 1_000_003 + i)
    receipt = sample_receipt(rng, rid, merchants, weights)
    clean = render_receipt(receipt, rng)
    level = rng.choices(["easy", "medium", "hard"], weights=[0.25, 0.45, 0.30])[0]
    photo, aug = augment(clean, nrng, level, thermal=receipt.merchant.style["ink"] == "thermal")
    path = Path(img_dir) / f"{rid}.jpg"
    photo.save(path, quality=aug["jpeg_quality"])
    text = _OCR.run(path).text
    if not keep:
        path.unlink(missing_ok=True)
    return {"id": rid, "level": level, "ocr_text": text, "label": receipt.label,
            "store_type": receipt.merchant.store_type}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sft")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4, help="số luồng torch mỗi worker")
    ap.add_argument("--retry-frac", type=float, default=0.15)
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--min-money", type=float, default=0.7, help="tỉ lệ tối thiểu số tiền vàng đọc được trong OCR")
    ap.add_argument("--min-names", type=float, default=0.7, help="độ giống tối thiểu tên món vàng với OCR")
    args = ap.parse_args()
    assert args.seed != 42, "seed 42 là seed của bộ dev/test"

    from datagen import catalog as C
    overlap = {n.lower() for v in TRAIN_MERCHANTS.values() for n in v} & \
              {n.lower() for v in C.MERCHANT_NAMES.values() for n in v}
    assert not overlap, f"tên cửa hàng train trùng dev/test: {overlap}"

    out = args.out if args.out.is_absolute() else ROOT / args.out
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"           # kết quả OCR (resume được nếu bị ngắt)
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r

    prefix = f"sft{args.seed}"
    todo = [(i, args.seed, prefix, str(img_dir), args.keep_images) for i in range(1, args.n + 1)
            if f"{prefix}_{i:05d}" not in done]
    print(f"{len(done)} đã có, OCR thêm {len(todo)} hoá đơn với {args.workers} worker...")
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.threads,)) as ex, \
                raw_path.open("a", encoding="utf-8") as f:
            for k, r in enumerate(ex.map(_job, todo, chunksize=4), 1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done[r["id"]] = r
                if k % 50 == 0 or k == len(todo):
                    el = time.time() - t0
                    print(f"  {k}/{len(todo)}  {el / k:.2f}s/hđ  còn ~{el / k * (len(todo) - k) / 60:.0f} phút",
                          flush=True)

    # ---- lọc + dựng hội thoại
    from app.agents.graph import validate_receipt
    sigs, heldout_merchants = heldout_signatures()
    rng = random.Random(args.seed)
    rows, n_dup, n_empty, n_lost, n_retry, kinds = [], 0, 0, 0, 0, {}
    for rid in sorted(done):
        r = done[rid]
        if len(r["ocr_text"].strip()) < 20:
            n_empty += 1
            continue
        if signature(r["label"]) in sigs or (r["label"].get("merchant") or "").lower() in heldout_merchants:
            n_dup += 1
            continue
        m_rate, n_sim = recoverability(r["ocr_text"], r["label"])
        if m_rate < args.min_money or n_sim < args.min_names:
            n_lost += 1
            continue
        gold = ordered(r["label"])
        fb = None
        if rng.random() < args.retry_frac and (c := corrupt(gold, rng)):
            bad, kind = c
            _, errs = validate_receipt(copy.deepcopy(bad))
            if errs:
                fb = (bad, errs)
                n_retry += 1
                kinds[kind] = kinds.get(kind, 0) + 1
        rows.append({"id": rid + ("_retry" if fb else ""), "source": "synthetic", "level": r["level"],
                     "store_type": r["store_type"], "money_rate": m_rate, "name_sim": n_sim, "messages": make_messages(r["ocr_text"], gold, fb)})

    sft = out / "sft.jsonl"
    with sft.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"-> {sft}: {len(rows)} mẫu ({n_retry} tự sửa lỗi {kinds}); loại {n_dup} trùng dev/test, "
          f"{n_empty} OCR rỗng, {n_lost} OCR mất thông tin (không thể suy ra nhãn)")


if __name__ == "__main__":
    main()
