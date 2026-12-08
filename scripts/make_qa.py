"""Sinh bộ câu hỏi Q&A (data/qa_questions.jsonl) với đáp án TÍNH TỪ NHÃN GỐC — không gõ tay.

    python scripts/make_qa.py            # ghi data/qa_questions.jsonl + in thống kê

Kho dữ liệu hỏi đáp ("sổ chi tiêu" của người dùng): 140 hoá đơn tổng hợp của split dev (8–11/2026),
nhãn đầy đủ. Không dùng ảnh MC-OCR (không có nhãn danh mục/món -> không tính được đáp án đúng).

Mỗi câu:
    id, split (dev: dùng khi chỉnh prompt | test: chỉ chạy khi báo cáo), type (lookup | compute | semantic),
    question, answer, answer_type (number | count | text | date | set | month),
    relevant_ids (hoá đơn liên quan — dùng cho recall@5 và kiểm tra trích dẫn),
    expected_tool (sql | retrieval | any) — để đo router chọn sai tool.
- lookup  : tra cứu 1 hoá đơn / 1 sự kiện cụ thể.
- compute : tổng, đếm, lớn nhất... -> cần SQL.
- semantic: hỏi theo NGHĨA, không trùng chữ với tên món ("đồ uống có cồn" -> Bia lon, Rượu nếp) -> retrieval.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dataset import load_split  # noqa: E402

OUT = ROOT / "data" / "qa_questions.jsonl"
CORPUS_SPLIT, CORPUS_SOURCE = "dev", "synth"


def corpus() -> list[dict]:
    rows = []
    for s in load_split(CORPUS_SPLIT, CORPUS_SOURCE):
        r = s.load_label()
        rows.append({"id": s.id, "merchant": r.merchant, "date": r.date, "total": r.total,
                     "category": r.category, "payment": r.payment_method, "discount": r.discount,
                     "items": [(it.name, it.line_total) for it in r.items]})
    return rows


def has_item(r, *kws) -> bool:
    return any(any(k in name.lower() for k in kws) for name, _ in r["items"])


def in_month(r, m: int) -> bool:
    return r["date"] is not None and r["date"].month == m and r["date"].year == 2026


def ids(rows) -> list[str]:
    return sorted(r["id"] for r in rows)


def merchants(rows) -> list[str]:
    return sorted({r["merchant"] for r in rows})


def build(R: list[dict]) -> list[dict]:
    Q: list[dict] = []

    def add(split, typ, question, answer, answer_type, rel, tool):
        Q.append({"id": f"q{len(Q) + 1:02d}", "split": split, "type": typ, "question": question,
                  "answer": answer, "answer_type": answer_type, "relevant_ids": ids(rel), "expected_tool": tool})

    def one(pred):
        rows = [r for r in R if pred(r)]
        assert len(rows) == 1, f"cần đúng 1 hoá đơn, có {len(rows)}"
        return rows[0]

    def sel(pred):
        return [r for r in R if pred(r)]

    # ------------------------------------------------------------------ tra cứu (lookup)
    r = one(lambda r: r["merchant"] == "Quán Lẩu Bếp Lửa" and r["date"] == date(2026, 11, 7))
    add("test", "lookup", "Hoá đơn ở Quán Lẩu Bếp Lửa ngày 7/11/2026 tổng cộng bao nhiêu tiền?", r["total"], "number", [r], "any")
    r = one(lambda r: r["merchant"] == "Chợ Sạch Bình Minh" and r["date"] == date(2026, 8, 11))
    add("test", "lookup", "Lần đi Chợ Sạch Bình Minh ngày 11/8 tôi trả bao nhiêu?", r["total"], "number", [r], "any")
    r = one(lambda r: r["merchant"] == "Nhà Hàng Lá Chuối" and r["date"] == date(2026, 9, 2) and r["total"] > 1_000_000)
    add("test", "lookup", "Bữa ở Nhà Hàng Lá Chuối ngày 2/9 hết bao nhiêu?", r["total"], "number", [r], "any")
    r = one(lambda r: r["merchant"] == "Siêu Thị Thành Đạt" and r["date"] == date(2026, 10, 13))
    add("test", "lookup", "Hoá đơn Siêu Thị Thành Đạt ngày 13/10 thanh toán bằng hình thức gì?", r["payment"], "text", [r], "any")
    r = one(lambda r: r["merchant"] == "Cơm Tấm Sài Gòn Xưa" and r["date"] == date(2026, 11, 10))
    add("test", "lookup", "Tôi trả hoá đơn Cơm Tấm Sài Gòn Xưa ngày 10/11 bằng cách nào?", r["payment"], "text", [r], "any")
    r = one(lambda r: has_item(r, "pin aa"))
    add("test", "lookup", "Tôi mua pin AA ở cửa hàng nào?", r["merchant"], "text", [r], "any")
    r = one(lambda r: has_item(r, "trà sữa trân châu"))
    add("test", "lookup", "Tôi uống trà sữa trân châu đường đen ở quán nào?", r["merchant"], "text", [r], "any")
    r = one(lambda r: has_item(r, "kẹo cao su"))
    add("test", "lookup", "Tôi mua kẹo cao su ngày nào?", r["date"].isoformat(), "date", [r], "any")
    r = one(lambda r: has_item(r, "xôi gà"))
    add("test", "lookup", "Hôm mua xôi gà xé tôi trả tổng cộng bao nhiêu?", r["total"], "number", [r], "any")
    r = one(lambda r: has_item(r, "sandwich"))
    add("test", "lookup", "Bánh mì sandwich trứng tôi mua ở đâu?", r["merchant"], "text", [r], "any")
    rows = sel(lambda r: r["date"] == date(2026, 8, 7))
    add("test", "lookup", "Ngày 7/8/2026 tôi đã chi tiêu ở những nơi nào?", merchants(rows), "set", rows, "any")
    rows = sel(lambda r: r["date"] == date(2026, 9, 25))
    add("test", "lookup", "Ngày 25/9 tôi có những hoá đơn ở đâu?", merchants(rows), "set", rows, "any")
    r = one(lambda r: r["merchant"] == "Bún Chả Hàng Mây")
    add("test", "lookup", "Tôi ăn ở Bún Chả Hàng Mây ngày nào?", r["date"].isoformat(), "date", [r], "any")
    r = one(lambda r: r["merchant"] == "Hủ Tiếu Nam Vang Kim Thành")
    add("test", "lookup", "Hoá đơn ở Hủ Tiếu Nam Vang Kim Thành bao nhiêu tiền?", r["total"], "number", [r], "any")
    r = max(sel(lambda r: r["merchant"] == "Cà Phê Muối Bà Tư"), key=lambda r: r["total"])
    add("test", "lookup", "Hoá đơn lớn nhất của tôi ở Cà Phê Muối Bà Tư là ngày nào?", r["date"].isoformat(), "date", [r], "any")
    r = one(lambda r: has_item(r, "cà phê lon"))
    add("test", "lookup", "Tôi mua cà phê lon ở cửa hàng nào?", r["merchant"], "text", [r], "any")
    # dev
    r = one(lambda r: r["merchant"] == "Quán Phở Hương Cũ" and r["date"] == date(2026, 11, 23))
    add("dev", "lookup", "Hoá đơn ở Quán Phở Hương Cũ ngày 23/11 tổng bao nhiêu?", r["total"], "number", [r], "any")
    r = one(lambda r: has_item(r, "bia lon 330"))
    add("dev", "lookup", "Tôi mua bia lon 330ml ở đâu?", r["merchant"], "text", [r], "any")
    rows = sel(lambda r: r["date"] == date(2026, 10, 31))
    add("dev", "lookup", "Ngày 31/10 tôi mua sắm ở những cửa hàng nào?", merchants(rows), "set", rows, "any")

    # ------------------------------------------------------------------ tính toán (compute)
    for m, split in [(8, "test"), (9, "test"), (10, "test"), (11, "dev")]:
        rows = sel(lambda r, m=m: in_month(r, m))
        add(split, "compute", f"Tháng {m}/2026 tôi chi tổng cộng bao nhiêu tiền?", sum(r["total"] for r in rows), "number", rows, "sql")
    rows = sel(lambda r: in_month(r, 11) and r["category"] == "food_and_drink")
    add("test", "compute", "Tháng 11 tôi chi bao nhiêu cho ăn uống?", sum(r["total"] for r in rows), "number", rows, "sql")
    rows = sel(lambda r: in_month(r, 9) and r["category"] == "groceries")
    add("test", "compute", "Tháng 9 tôi tiêu bao nhiêu tiền đi siêu thị, tạp hoá?", sum(r["total"] for r in rows), "number", rows, "sql")
    rows = sel(lambda r: r["merchant"] == "Bún Bò Huế O Thoa")
    add("test", "compute", "Tôi đã ăn ở Bún Bò Huế O Thoa bao nhiêu lần?", len(rows), "count", rows, "sql")
    rows = sel(lambda r: r["merchant"] == "Siêu Thị Mini An Phú")
    add("test", "compute", "Tổng số tiền tôi đã chi ở Siêu Thị Mini An Phú là bao nhiêu?", sum(r["total"] for r in rows), "number", rows, "sql")
    rows = sel(lambda r: in_month(r, 10))
    add("test", "compute", "Trong tháng 10 tôi được giảm giá tổng cộng bao nhiêu?", sum(r["discount"] for r in rows), "number", rows, "sql")
    r = max(sel(lambda r: in_month(r, 9)), key=lambda r: r["total"])
    add("test", "compute", "Hoá đơn lớn nhất tháng 9 là bao nhiêu tiền?", r["total"], "number", [r], "sql")
    rows = sel(lambda r: in_month(r, 10) and r["payment"] == "bank_transfer")
    add("test", "compute", "Tháng 10 có bao nhiêu hoá đơn tôi trả bằng chuyển khoản?", len(rows), "count", rows, "sql")
    rows = sel(lambda r: r["payment"] == "e_wallet")
    add("test", "compute", "Tôi đã chi tổng cộng bao nhiêu qua ví điện tử?", sum(r["total"] for r in rows), "number", rows, "sql")
    by = defaultdict(int)
    for r in R:
        by[r["merchant"]] += r["total"]
    top = max(by, key=by.get)
    add("test", "compute", "Cửa hàng nào tôi chi nhiều tiền nhất?", top, "text", sel(lambda r: r["merchant"] == top), "sql")
    rows = sel(lambda r: r["total"] > 1_000_000)
    add("test", "compute", "Có bao nhiêu hoá đơn trên 1 triệu đồng?", len(rows), "count", rows, "sql")
    rows = sel(lambda r: has_item(r, "bột giặt"))
    add("test", "compute", "Tôi đã mua bột giặt bao nhiêu lần?", len(rows), "count", rows, "sql")
    add("test", "compute", "Tổng cộng tôi đã tiêu bao nhiêu tiền cho bột giặt?",
        sum(lt for r in rows for n, lt in r["items"] if "bột giặt" in n.lower()), "number", rows, "sql")
    rows = sel(lambda r: r["date"] and date(2026, 11, 1) <= r["date"] <= date(2026, 11, 7))
    add("test", "compute", "Từ ngày 1/11 đến 7/11/2026 tôi chi bao nhiêu?", sum(r["total"] for r in rows), "number", rows, "sql")
    bym = defaultdict(int)
    for r in R:
        if r["date"]:
            bym[r["date"].month] += r["total"]
    topm = max(bym, key=bym.get)
    add("test", "compute", "Tháng nào tôi chi tiêu nhiều nhất?", topm, "month", sel(lambda r: in_month(r, topm)), "sql")
    byd = defaultdict(int)
    for r in sel(lambda r: in_month(r, 10)):
        byd[r["date"]] += r["total"]
    topd = max(byd, key=byd.get)
    add("test", "compute", "Ngày nào trong tháng 10 tôi chi nhiều tiền nhất?", topd.isoformat(), "date",
        sel(lambda r: r["date"] == topd), "sql")
    rows = sel(lambda r: r["category"] == "food_and_drink" and in_month(r, 8))
    add("test", "compute", "Tháng 8 tôi có bao nhiêu hoá đơn ăn uống?", len(rows), "count", rows, "sql")
    rows = sel(lambda r: r["merchant"] in ("Cà Phê Gió Chiều",))
    add("dev", "compute", "Tôi đã đến Cà Phê Gió Chiều mấy lần?", len(rows), "count", rows, "sql")
    rows = sel(lambda r: r["payment"] == "card")
    add("dev", "compute", "Tổng số tiền tôi quẹt thẻ là bao nhiêu?", sum(r["total"] for r in rows), "number", rows, "sql")

    # ------------------------------------------------------------------ ngữ nghĩa (semantic)
    def concept(split, question, *kws, answer="merchants"):
        rows = sel(lambda r: has_item(r, *kws))
        if answer == "merchants":
            add(split, "semantic", question, merchants(rows), "set", rows, "retrieval")
        else:  # ngày gần nhất
            r = max(rows, key=lambda r: r["date"])
            add(split, "semantic", question, r["date"].isoformat(), "date", rows, "retrieval")

    concept("test", "Tôi đã mua đồ uống có cồn ở những quán nào?", "bia", "rượu")
    concept("test", "Tôi mua đồ giặt giũ ở những cửa hàng nào?", "bột giặt", "nước xả vải")
    concept("test", "Đồ vệ sinh cá nhân (đánh răng, gội đầu) tôi hay mua ở đâu?", "kem đánh răng", "dầu gội")
    concept("test", "Tôi có mua phụ kiện điện tử nào không? Mua ở những cửa hàng nào?", "sạc cáp", "pin aa")
    concept("test", "Lần gần nhất tôi mua đồ điện tử là ngày nào?", "sạc cáp", "pin aa", answer="latest")
    concept("test", "Trái cây tươi tôi mua ở những đâu?", "chuối", "táo", "cam sành")
    concept("test", "Tôi ăn bánh ngọt tráng miệng ở những quán cà phê nào?", "tiramisu", "croissant")
    concept("test", "Đồ ăn sáng nhanh gọn kiểu cơm nắm, xôi tôi mua ở đâu?", "cơm nắm", "xôi gà", "sandwich")
    concept("test", "Tôi mua thịt tươi sống ở những nơi nào?", "thịt heo", "thịt bò", "ức gà")
    concept("test", "Rau củ tươi để nấu ăn tôi mua ở cửa hàng nào?", "cải ngọt", "cà chua", "khoai tây đà lạt")
    concept("test", "Tôi đã ăn mực hoặc món hải sản ở những quán nào?", "mực", "hải sản")
    concept("test", "Những quán nào tôi uống cà phê muối?", "cà phê muối")
    concept("test", "Đồ rửa bát tôi mua ở đâu?", "nước rửa chén")
    concept("test", "Tôi mua nước uống tăng lực ở những cửa hàng nào?", "nước tăng lực")
    concept("test", "Lần gần nhất tôi uống nước dừa là ngày nào?", "nước dừa", answer="latest")
    concept("test", "Tôi mua gạo nấu cơm ở đâu?", "gạo")
    concept("dev", "Tôi uống nước dừa ở những quán nào?", "nước dừa")
    concept("dev", "Lần gần nhất tôi uống rượu bia là ngày nào?", "bia", "rượu", answer="latest")
    concept("dev", "Tôi mua đồ ăn vặt như snack, hạt hướng dương ở đâu?", "snack", "hướng dương", "kẹo")
    return Q


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    R = corpus()
    Q = build(R)
    OUT.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in Q), encoding="utf-8")
    from collections import Counter
    print(f"Kho: {len(R)} hoá đơn ({CORPUS_SPLIT}/{CORPUS_SOURCE}). Ghi {len(Q)} câu -> {OUT}")
    print("Theo split/loại:", dict(Counter((q["split"], q["type"]) for q in Q)))


if __name__ == "__main__":
    main()
