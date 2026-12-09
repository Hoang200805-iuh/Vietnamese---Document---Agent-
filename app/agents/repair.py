"""Sửa dòng món dựa trên BẰNG CHỨNG trong văn bản OCR (chạy sau model, trước bước kiểm tra).

Model OCR->JSON (nhất là Qwen-7B) hay: bỏ trống unit_price dù hoá đơn có cột "Đ.giá"; để SL = 1 khi tên món
xuống dòng ("Nước ép / dưa hấu"); cắt mất nửa sau tên món. OCR đôi khi đọc nhầm chữ số SL ("1" -> "7").
Bước này KHÔNG tự tính hay đoán: chỉ dùng các số/chữ ĐƯỢC IN trên đúng dòng của món.

  1. Tìm dòng OCR của món: dòng chứa line_total, đầu dòng (có thể ghép dòng chữ ngay dưới nếu tên xuống dòng)
     giống tên món.
  2. line_total in 2 lần (cột Đ.giá + cột T.Tiền) mà qty != 1 (SL bị đọc nhầm)            -> qty = 1
  3. (qty, unit_price) của model không khớp line_total hoặc unit_price trống, mà dòng có in
     số nhỏ q và số tiền u với q * u == line_total                                          -> qty = q, unit_price = u
     (u == line_total chỉ nhận khi nó được in 2 lần — không lấy chính số thành tiền làm đơn giá)
  4. Tên model = phần đầu dòng, phần còn lại nằm ở dòng chữ ngay dưới                       -> ghép tên đầy đủ
Hàng cân ký (SL thập phân) không đụng tới: q phải là số nguyên nhỏ.
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_NUM = re.compile(r"\d{1,3}(?:[.,]\d{3})+|\d+")
_STOP = re.compile(r"t[oổ]ng|c[oộ]ng|thanh to[aá]n|gi[aả]m|vat|thu[eế]|ti[eề]n|s[oố] m[aặ]t|chi[eế]t", re.I)
MAX_QTY = 99


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return " ".join("".join(c for c in s if unicodedata.category(c) != "Mn").split())


def _numbers(line: str) -> list[int]:
    return [int(re.sub(r"[.,]", "", m)) for m in _NUM.findall(line)]


def _head(line: str) -> str:
    """Phần chữ ở đầu dòng, trước cột số đầu tiên."""
    return re.split(r"\s{2,}|\s\d|^\d", line.strip(), maxsplit=1)[0].strip()


def _rows(ocr_text: str) -> list[dict]:
    lines = [ln for ln in ocr_text.splitlines() if ln.strip()]
    rows = []
    for i, ln in enumerate(lines):
        nums = _numbers(ln)
        if not nums:
            continue
        head = _head(ln)
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        # phần sau của tên xuống dòng: dòng chữ (không số) bắt đầu bằng chữ THƯỜNG ("dưa hấu", "giã tay");
        # dòng viết hoa đầu thường là tên món kế tiếp hoặc chữ khác -> không ghép
        cont = nxt if (nxt and nxt[0].isalpha() and nxt[0].islower() and not _NUM.search(nxt)
                       and not _STOP.search(nxt) and len(nxt) <= 40) else ""
        rows.append({"head": head, "full": f"{head} {cont}".strip() if cont else head, "nums": nums})
    return rows


def _row_for(name: str, line_total: int, rows: list[dict]) -> dict | None:
    key = _fold(name)
    best, best_score = None, 0.0
    for r in rows:
        if line_total not in r["nums"] or not r["head"]:
            continue
        score = max(fuzz.ratio(key, _fold(r["head"])), fuzz.ratio(key, _fold(r["full"])))
        if score > best_score:
            best, best_score = r, score
    return best if best_score >= 70 else None


def repair_items(receipt: dict, ocr_text: str | None) -> tuple[dict, list[str]]:
    """-> (receipt đã sửa, ghi chú các chỗ đã sửa). Không có OCR (VLM) -> giữ nguyên."""
    items = receipt.get("items") or []
    if not ocr_text or not items:
        return receipt, []
    rows = _rows(ocr_text)
    notes, fixed = [], []
    for it in items:
        it = dict(it)
        lt, q = it.get("line_total"), it.get("qty") or 1
        row = _row_for(it.get("name") or "", lt, rows) if isinstance(lt, int) and lt > 0 else None
        if row:
            nums = row["nums"]
            money = [n for n in nums if n >= 100]
            twice = money.count(lt) >= 2
            if twice and abs(q * lt - lt) > 1:
                notes.append(f"{it['name']}: SL {q} -> 1 (đơn giá in bằng thành tiền)")
                it["qty"], q = 1, 1
            u_model = it.get("unit_price")
            consistent = u_model is not None and abs(q * u_model - lt) <= 1
            if not consistent:
                small = [n for n in nums if 1 <= n <= MAX_QTY]
                pairs = [(qq, u) for qq in ([q] + small) for u in money
                         if abs(qq * u - lt) <= 1 and (u != lt or twice)]
                if pairs:
                    qq, u = pairs[0]                       # ưu tiên giữ SL của model nếu đã khớp
                    if qq != q:
                        notes.append(f"{it['name']}: SL {q} -> {qq} (in trên hoá đơn)")
                    if u != u_model:
                        notes.append(f"{it['name']}: đơn giá {u_model} -> {u} (in trên hoá đơn)")
                    it["qty"], it["unit_price"] = qq, u
            # tên bị cắt: model chỉ lấy dòng đầu, phần sau tên nằm ở dòng chữ ngay dưới
            nm = _fold(it.get("name") or "")
            if row["full"] != row["head"] and nm == _fold(row["head"]):
                notes.append(f"{it['name']}: tên đầy đủ '{row['full']}'")
                it["name"] = row["full"]
        fixed.append(it)
    return {**receipt, "items": fixed}, notes
