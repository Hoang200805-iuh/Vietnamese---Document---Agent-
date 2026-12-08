"""Tổng hợp kết quả các baseline tuần 2 thành bảng Markdown + phân loại lỗi hay gặp nhất.

Chạy SAU scripts/run_baseline.py (không gọi model, chỉ đọc dự đoán đã lưu):

    python scripts/report_baselines.py --split test                 # in ra màn hình
    python scripts/report_baselines.py --split test --out outputs/reports/week2_test.md

Cấu hình (tên, thư mục dự đoán, giá token) lấy từ eval/configs/baselines.yaml.
Mọi số đều tách riêng ảnh tổng hợp (synth, nhãn đầy đủ) và ảnh thật MC-OCR (chỉ merchant/date/total).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dataset import Sample, load_split  # noqa: E402
from app.schemas import Receipt  # noqa: E402
from eval.extraction import TEXT_THRESHOLD, evaluate, load_pred, match_items, text_sim  # noqa: E402

SOURCES = {"synth": "tổng hợp", "mcocr": "ảnh thật MC-OCR"}


# ---------------------------------------------------------------------------
# Phân loại lỗi trên từng hoá đơn
# ---------------------------------------------------------------------------
def _digits_close(a: int, b: int) -> bool:
    """Cùng số chữ số và lệch tối đa 2 chữ số -> nhiều khả năng là đọc nhầm ký tự (OCR/VLM)."""
    sa, sb = str(a), str(b)
    return len(sa) == len(sb) and sum(x != y for x, y in zip(sa, sb)) <= 2


def classify_errors(gold: Receipt, pred: Receipt | None, annotated: set[str] | None) -> list[str]:
    """Trả về danh sách nhãn lỗi (mỗi loại tối đa 1 lần / hoá đơn)."""
    if pred is None:
        return ["Output hỏng: không parse được JSON / sai schema"]
    has = lambda f: annotated is None or f in annotated  # noqa: E731
    errs: list[str] = []

    if has("total") and gold.total is not None:
        if pred.total is None:
            errs.append("total: bỏ trống")
        elif pred.total != gold.total:
            if gold.subtotal is not None and pred.total == gold.subtotal and gold.discount:
                errs.append("total: lấy tổng trước giảm giá (quên trừ giảm giá)")
            elif pred.total in (gold.total * 10, gold.total // 10) or pred.total * 1000 == gold.total:
                errs.append("total: sai bậc (thừa/thiếu chữ số 0, '45' thay vì 45000)")
            elif _digits_close(pred.total, gold.total):
                errs.append("total: đọc nhầm 1–2 chữ số")
            else:
                errs.append("total: lấy nhầm con số khác trên hoá đơn (tiền khách đưa, tiền hàng, mã số...)")

    if has("date") and gold.date is not None:
        if pred.date is None:
            errs.append("date: bỏ trống")
        elif pred.date != gold.date:
            g, p = gold.date, pred.date
            if (p.day, p.month) == (g.month, g.day):
                errs.append("date: đảo ngày/tháng")
            elif (p.day, p.month) == (g.day, g.month):
                errs.append("date: sai năm")
            else:
                errs.append("date: sai ngày")

    if has("merchant") and gold.merchant:
        if not pred.merchant:
            errs.append("merchant: bỏ trống")
        elif text_sim(gold.merchant, pred.merchant) < TEXT_THRESHOLD:
            errs.append("merchant: sai tên (lấy nhầm dòng / sai dấu)")

    if has("subtotal"):
        if gold.subtotal is not None and pred.subtotal is None:
            errs.append("subtotal: bỏ trống")
        elif gold.subtotal is not None and pred.subtotal != gold.subtotal:
            errs.append("subtotal: sai giá trị")
        elif gold.subtotal is None and pred.subtotal is not None:
            errs.append("subtotal: điền khi hoá đơn không in")

    if has("payment_method") and gold.payment_method != pred.payment_method:
        errs.append("payment_method: bỏ trống" if pred.payment_method is None and gold.payment_method
                    else "payment_method: sai / bịa")

    if has("category") and gold.category is not None and gold.category != pred.category:
        errs.append("category: sai danh mục")

    if (annotated is None or "items" in annotated) and gold.items:
        pairs = match_items(gold.items, pred.items)
        if len(pairs) < len(gold.items):
            errs.append("items: bỏ sót dòng món")
        if len(pred.items) > len(pairs):
            errs.append("items: thừa dòng (gộp/tách dòng, đưa dòng tổng/giảm giá vào món)")
        if any(gold.items[i].line_total != pred.items[j].line_total for i, j in pairs):
            errs.append("items: sai thành tiền dòng")
        if any(text_sim(gold.items[i].name, pred.items[j].name) < TEXT_THRESHOLD for i, j in pairs):
            errs.append("items: sai tên món (dấu/chính tả)")
        if any(gold.items[i].qty != pred.items[j].qty or gold.items[i].unit_price != pred.items[j].unit_price
               for i, j in pairs):
            errs.append("items: sai số lượng / đơn giá")
    return errs


# ---------------------------------------------------------------------------
def pct(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def lat_stats(timings: dict, samples: list[Sample]) -> dict | None:
    lat = [timings[s.id] for s in samples if s.id in timings]
    if not lat:
        return None
    lat.sort()
    return {"p50": statistics.median(lat), "p95": lat[math.ceil(0.95 * len(lat)) - 1], "mean": statistics.mean(lat)}


def cost_per_doc(cfg: dict, metas: dict, samples: list[Sample]) -> tuple[str, str]:
    """(token vào/ra trung bình, chi phí USD trung bình / ảnh)."""
    rows = [metas[s.id] for s in samples if s.id in metas]
    if not rows:
        return "–", ("0 (local)" if cfg.get("price_per_1m_tokens") is None else "–")
    tin = statistics.mean(r["in_tokens"] for r in rows)
    tout = statistics.mean(r["out_tokens"] for r in rows)
    price = cfg.get("price_per_1m_tokens")
    if price is None:
        cost = "0 (local)"
    elif price.get("input") is None or price.get("output") is None:
        cost = "chưa điền giá"
    else:
        cost = f"${(tin * price['input'] + tout * price['output']) / 1e6:.5f}"
    return f"{tin:.0f} / {tout:.0f}", cost


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--config", type=Path, default=ROOT / "eval" / "configs" / "baselines.yaml")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    cfgs = yaml.safe_load(a.config.read_text(encoding="utf-8"))["baselines"]
    lines: list[str] = []
    w = lines.append
    reports: dict[str, dict] = {}

    for src, src_name in SOURCES.items():
        samples = [s for s in load_split(a.split, src) if s.has_label]
        if not samples:
            continue
        w(f"\n### Extraction — {a.split}, {src_name} (n = {len(samples)})\n")
        if src == "synth":
            w("| Cấu hình | Field F1 | P | R | Total exact-match | Item F1 | Hoá đơn đúng hoàn toàn"
              " | Output hỏng | Latency p50 / p95 (s) | Token vào / ra | Chi phí / ảnh |")
            w("|---|---|---|---|---|---|---|---|---|---|---|")
        else:
            w("| Cấu hình | Field F1 (3 trường) | Merchant F1 | Date F1 | Total exact-match"
              " | Output hỏng | Latency p50 / p95 (s) |")
            w("|---|---|---|---|---|---|---|")
        for cfg in cfgs:
            pred_dir = ROOT / cfg["preds"]
            done = [s for s in samples if (pred_dir / f"{s.id}.json").exists()]
            if not done:
                w(f"| {cfg['name']} | chưa chạy |" + " |" * (9 if src == "synth" else 5))
                continue
            rep, _ = evaluate(done, pred_dir)
            reports[f"{cfg['key']}_{src}"] = rep
            timings = json.loads((pred_dir / "_timings.json").read_text(encoding="utf-8"))
            metas_p = pred_dir / "_meta.json"
            metas = json.loads(metas_p.read_text(encoding="utf-8")) if metas_p.exists() else {}
            ls = lat_stats(timings, done)
            lat = f"{ls['p50']:.1f} / {ls['p95']:.1f}" if ls else "–"
            name = cfg["name"] + ("" if len(done) == len(samples) else f" ({len(done)}/{len(samples)} ảnh)")
            raw_ok = [metas[s.id]["raw_schema_ok"] for s in done if "raw_schema_ok" in metas.get(s.id, {})]
            if raw_ok:   # VLM: output gốc đúng schema bao nhiêu % trước bước đổi tên khoá
                name += f" (đúng schema gốc {sum(raw_ok)}/{len(raw_ok)})"
            pf = rep["per_field"]
            if src == "synth":
                tok, cost = cost_per_doc(cfg, metas, done)
                w(f"| {name} | **{pct(rep['field_f1_micro'])}** | {pct(rep['field_precision_micro'])}"
                  f" | {pct(rep['field_recall_micro'])} | **{pct(rep['total_exact_match'])}** | {pct(rep['item_f1'])}"
                  f" | {pct(rep['perfect_docs'])} | {rep['parse_failures']} | {lat} | {tok} | {cost} |")
            else:
                w(f"| {name} | **{pct(rep['field_f1_micro'])}** | {pct(pf['merchant']['f1'])} | {pct(pf['date']['f1'])}"
                  f" | **{pct(rep['total_exact_match'])}** | {rep['parse_failures']} | {lat} |")

    # F1 từng trường trên ảnh tổng hợp (nhãn đầy đủ)
    keys = [c["key"] for c in cfgs if f"{c['key']}_synth" in reports]
    if keys:
        w(f"\n### F1 từng trường — {a.split}, tổng hợp\n")
        w("| Trường | " + " | ".join(keys) + " |")
        w("|---|" + "---|" * len(keys))
        for f in reports[f"{keys[0]}_synth"]["per_field"]:
            w(f"| {f} | " + " | ".join(pct(reports[f'{k}_synth']['per_field'][f]['f1']) for k in keys) + " |")

    # Lỗi hay gặp nhất của từng cách
    w(f"\n### {a.top} lỗi hay gặp nhất mỗi cấu hình — {a.split} (số hoá đơn bị lỗi / số hoá đơn được chấm trường đó)\n")
    for cfg in cfgs:
        pred_dir = ROOT / cfg["preds"]
        samples = [s for s in load_split(a.split) if s.has_label and (pred_dir / f"{s.id}.json").exists()]
        if not samples:
            continue
        cnt: Counter = Counter()
        by_src: dict[str, Counter] = defaultdict(Counter)
        examples: dict[str, list[str]] = defaultdict(list)
        for s in samples:
            for e in classify_errors(s.load_label(), load_pred(pred_dir, s.id), s.annotated_fields):
                cnt[e] += 1
                by_src[e][s.source] += 1
                if len(examples[e]) < 3:
                    examples[e].append(s.id)
        w(f"**{cfg['name']}** (n = {len(samples)})\n")
        w("| # | Lỗi | Số hoá đơn | tổng hợp / MC-OCR | Ví dụ |")
        w("|---|---|---|---|---|")
        for i, (e, c) in enumerate(cnt.most_common(a.top), 1):
            w(f"| {i} | {e} | {c} | {by_src[e]['synth']} / {by_src[e]['mcocr']} | {', '.join(examples[e])} |")
        w("")

    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
        print(f"\nĐã ghi {a.out}")


if __name__ == "__main__":
    main()
