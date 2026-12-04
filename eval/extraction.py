"""Chấm điểm trích xuất hoá đơn: field-level precision / recall / F1 + total exact-match.

Dự đoán: mỗi ảnh 1 file JSON <pred-dir>/<id>.json (cùng schema Receipt). Thiếu file hoặc JSON hỏng
= dự đoán rỗng (mọi trường thành FN) và được đếm vào `parse_failures`.

Quy tắc đếm cho mỗi trường (sau chuẩn hoá):
    nhãn có, dự đoán có, khớp        -> TP
    nhãn có, dự đoán có, KHÔNG khớp  -> FP + FN   (đọc sai = vừa thêm cái sai vừa thiếu cái đúng)
    nhãn có, dự đoán không có        -> FN
    nhãn không có, dự đoán có        -> FP        (bịa thông tin)
    discount = 0 được coi là "không có".
Danh sách món: ghép cặp món dự đoán <-> món nhãn (tên gần giống + thành tiền), rồi chấm từng
thuộc tính name/qty/unit_price/line_total; món thừa -> FP, món thiếu -> FN.

    python -m eval.extraction --pred-dir outputs/baseline_a --split test
    python -m eval.extraction --self-test --split test        # nhãn so với chính nó -> phải ra 1.0
    python -m eval.extraction --pred-dir ... --split test --source web --out outputs/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from app.dataset import Sample, load_split
from app.normalize import normalize_text
from app.schemas import Receipt

SCALAR_FIELDS = ["merchant", "date", "subtotal", "discount", "total", "payment_method", "category"]
ITEM_FIELDS = ["name", "qty", "unit_price", "line_total"]
ALL_FIELDS = SCALAR_FIELDS + [f"items.{f}" for f in ITEM_FIELDS]
TEXT_THRESHOLD = 85  # % giống nhau (rapidfuzz ratio) để coi tên là khớp


# ---------------------------------------------------------------------------
# So khớp giá trị
# ---------------------------------------------------------------------------
def text_sim(a: str | None, b: str | None) -> float:
    return fuzz.ratio(normalize_text(a), normalize_text(b))


def present(field_name: str, v) -> bool:
    if v is None or v == "":
        return False
    return not (field_name.endswith("discount") and v == 0)


def values_match(field_name: str, gold, pred, text_threshold: float) -> bool:
    if field_name in ("merchant", "items.name"):
        return text_sim(gold, pred) >= text_threshold
    if field_name == "items.qty":
        return abs(float(gold) - float(pred)) < 1e-6
    return gold == pred  # tiền (int), ngày (date), enum (str) đều đã được schema chuẩn hoá


# ---------------------------------------------------------------------------
@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp, self.fp, self.fn = self.tp + other.tp, self.fp + other.fp, self.fn + other.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_value(counts: Counts, field_name: str, gold, pred, text_threshold: float) -> bool:
    g, p = present(field_name, gold), present(field_name, pred)
    if g and p:
        if values_match(field_name, gold, pred, text_threshold):
            counts.tp += 1
            return True
        counts.fp += 1
        counts.fn += 1
    elif g:
        counts.fn += 1
    elif p:
        counts.fp += 1
    return not g and not p


def match_items(gold: list, pred: list) -> list[tuple[int, int]]:
    """Ghép cặp tham lam theo điểm giống nhau (tên + thành tiền). Trả về [(i_gold, j_pred)]."""
    cands = []
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            name = text_sim(g.name, p.name) / 100
            same_total = g.line_total == p.line_total
            if name >= 0.5 or same_total:
                cands.append((name + 0.5 * same_total, i, j))
    pairs, used_g, used_p = [], set(), set()
    for _, i, j in sorted(cands, reverse=True):
        if i not in used_g and j not in used_p:
            pairs.append((i, j))
            used_g.add(i)
            used_p.add(j)
    return pairs


@dataclass
class DocResult:
    id: str
    fields: dict[str, Counts] = field(default_factory=lambda: defaultdict(Counts))
    total_match: bool | None = None   # None nếu nhãn không có total
    items_exact: int = 0              # số món đúng toàn bộ thuộc tính
    n_gold_items: int = 0
    n_pred_items: int = 0
    parse_failed: bool = False

    @property
    def perfect(self) -> bool:
        return all(c.fp == 0 and c.fn == 0 for c in self.fields.values())


def score_document(rid: str, gold: Receipt, pred: Receipt | None, text_threshold: float = TEXT_THRESHOLD,
                   annotated: set[str] | None = None) -> DocResult:
    """annotated: tập trường đã gán nhãn (None = tất cả). Trường chưa gán nhãn bị bỏ qua hoàn toàn."""
    res = DocResult(rid, parse_failed=pred is None)
    pred = pred or Receipt()
    for f in SCALAR_FIELDS:
        if annotated is None or f in annotated:
            score_value(res.fields[f], f, getattr(gold, f), getattr(pred, f), text_threshold)
    if gold.total is not None and (annotated is None or "total" in annotated):
        res.total_match = pred.total == gold.total
    if annotated is not None and "items" not in annotated:
        return res

    res.n_gold_items, res.n_pred_items = len(gold.items), len(pred.items)
    pairs = match_items(gold.items, pred.items)
    for i, j in pairs:
        ok = [score_value(res.fields[f"items.{f}"], f"items.{f}", getattr(gold.items[i], f),
                          getattr(pred.items[j], f), text_threshold) for f in ITEM_FIELDS]
        res.items_exact += all(ok)
    matched_g, matched_p = {i for i, _ in pairs}, {j for _, j in pairs}
    for i, g in enumerate(gold.items):
        if i not in matched_g:
            for f in ITEM_FIELDS:
                score_value(res.fields[f"items.{f}"], f"items.{f}", getattr(g, f), None, text_threshold)
    for j, p in enumerate(pred.items):
        if j not in matched_p:
            for f in ITEM_FIELDS:
                score_value(res.fields[f"items.{f}"], f"items.{f}", None, getattr(p, f), text_threshold)
    return res


# ---------------------------------------------------------------------------
def load_pred(pred_dir: Path, rid: str) -> Receipt | None:
    path = pred_dir / f"{rid}.json"
    if not path.exists():
        return None
    try:
        return Receipt.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001 — output hỏng của model tính là thất bại, không làm sập eval
        return None


def aggregate(results: list[DocResult]) -> dict:
    per_field = {f: Counts() for f in ALL_FIELDS}
    for r in results:
        for f, c in r.fields.items():
            per_field[f].add(c)
    micro = Counts()
    for c in per_field.values():
        micro.add(c)
    with_total = [r for r in results if r.total_match is not None]
    gold_items = sum(r.n_gold_items for r in results)
    pred_items = sum(r.n_pred_items for r in results)
    exact = sum(r.items_exact for r in results)
    item_p = exact / pred_items if pred_items else 1.0
    item_r = exact / gold_items if gold_items else 1.0
    rnd = lambda x: round(x, 4)  # noqa: E731
    return {
        "n_docs": len(results),
        "field_f1_micro": rnd(micro.f1),
        "field_precision_micro": rnd(micro.precision),
        "field_recall_micro": rnd(micro.recall),
        "total_exact_match": rnd(sum(r.total_match for r in with_total) / len(with_total)) if with_total else None,
        "item_f1": rnd(2 * item_p * item_r / (item_p + item_r)) if item_p + item_r else 0.0,
        "perfect_docs": rnd(sum(r.perfect for r in results) / len(results)) if results else None,
        "parse_failures": sum(r.parse_failed for r in results),
        # trường không có dữ liệu chấm (vd. items của nhãn một phần) -> None, không phải 1.0
        "per_field": {f: ({"precision": rnd(c.precision), "recall": rnd(c.recall), "f1": rnd(c.f1)}
                          if c.tp + c.fp + c.fn else {"precision": None, "recall": None, "f1": None})
                         | {"tp": c.tp, "fp": c.fp, "fn": c.fn} for f, c in per_field.items()},
    }


def evaluate(samples: list[Sample], pred_dir: Path | None, self_test: bool = False,
             text_threshold: float = TEXT_THRESHOLD) -> tuple[dict, list[DocResult]]:
    results = []
    for s in samples:
        if not s.has_label:
            continue
        gold = s.load_label()
        pred = gold.model_copy(deep=True) if self_test else load_pred(pred_dir, s.id)
        results.append(score_document(s.id, gold, pred, text_threshold, s.annotated_fields))
    return aggregate(results), results


def print_report(rep: dict, title: str) -> None:
    print(f"\n== {title}  (n = {rep['n_docs']} hoá đơn, parse lỗi: {rep['parse_failures']})")
    print(f"Field F1 (micro): {rep['field_f1_micro']:.4f}   P = {rep['field_precision_micro']:.4f}"
          f"   R = {rep['field_recall_micro']:.4f}")
    tem = rep["total_exact_match"]
    print(f"Total exact-match: {tem:.4f}" if tem is not None else "Total exact-match: -")
    print(f"Item F1 (cả dòng đúng): {rep['item_f1']:.4f}   Hoá đơn đúng hoàn toàn (trên các trường có nhãn): {rep['perfect_docs']:.4f}")
    print(f"\n{'Trường':<18}{'P':>8}{'R':>8}{'F1':>8}{'TP':>7}{'FP':>6}{'FN':>6}")
    for f, m in rep["per_field"].items():
        if m["f1"] is None:
            print(f"{f:<18}{'-':>8}{'-':>8}{'-':>8}{0:>7}{0:>6}{0:>6}   (không có nhãn)")
            continue
        print(f"{f:<18}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{m['tp']:>7}{m['fp']:>6}{m['fn']:>6}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--source", choices=["synth", "web", "real", "mcocr"], help="chỉ chấm 1 nguồn")
    ap.add_argument("--self-test", action="store_true", help="dùng nhãn làm dự đoán (kết quả phải = 1.0)")
    ap.add_argument("--text-threshold", type=float, default=TEXT_THRESHOLD)
    ap.add_argument("--out", type=Path, help="ghi báo cáo JSON (kèm kết quả từng hoá đơn)")
    a = ap.parse_args()
    if not a.self_test and not a.pred_dir:
        ap.error("cần --pred-dir hoặc --self-test")

    samples = load_split(a.split, a.source)
    rep, results = evaluate(samples, a.pred_dir, a.self_test, a.text_threshold)
    title = f"{'SELF-TEST' if a.self_test else a.pred_dir} | split={a.split}" + (f" | source={a.source}" if a.source else "")
    print_report(rep, title)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        rep["docs"] = [{"id": r.id, "total_match": r.total_match, "perfect": r.perfect, "parse_failed": r.parse_failed,
                        "fields": {f: vars(c) for f, c in r.fields.items()}} for r in results]
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nĐã ghi {a.out}")
    if a.self_test and rep["field_f1_micro"] != 1.0:
        print("SELF-TEST THẤT BẠI: nhãn so với chính nó phải ra 1.0")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
