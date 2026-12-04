"""Baseline A (luật/regex) trên văn bản OCR mẫu — không cần model."""
from app.baselines.rules import extract, money_tokens

SYNTH_TWO_LINE = """MART XANH PHÚ MỸ
136 Lý Thường Kiệt, Quận Ninh Kiều, Cần Thơ
ĐT:0972.154.126
HOÁ ĐƠN BÁN HÀNG
Ngày: 08/11/2026 Giờ: 21:04
Bột giặt 3kg
2x163.900 đ            327.800 đ
Cải ngọt
0,699 x 37.000 đ            25.900 đ
Tổng tiền hàng:            353.700 đ
Chiết khấu (15%):            -53.000 đ
TỔNG TIỀN:            300.700 đ
Hình thức TT:            TIỀN MẶT"""

MCOCR_STYLE = """MINIMART ANAN
Chợ Sủi Phú Thị Gia Lâm
HÓA ĐƠN BÁN HÀNG
Tên hàng SL ĐVT Đơn giá Thành tiền
8934780219308 Bánh tipo salsa 360g NT
1   HOP     33,000     33,000
Tổng cộng:            33,000
Tiền khách trả:       VND           50,000
Số GD: 0C0AB22 Ngày: 16/08/2020-17:18"""


def test_money_tokens_skip_phone_numbers():
    assert money_tokens("ĐT: 0983.767.604") == []
    assert money_tokens("TỔNG: 1.234.100 đ") == [1234100]
    assert money_tokens("16,200.00   35 000") == [16200, 35000]


def test_two_line_layout_with_discount():
    r = extract(SYNTH_TWO_LINE)
    assert r["merchant"] == "MART XANH PHÚ MỸ" and r["date"] == "2026-11-08"
    assert (r["subtotal"], r["discount"], r["total"]) == (353700, 53000, 300700)
    assert r["payment_method"] == "cash" and r["category"] == "groceries"
    assert [(i["name"], i["qty"], i["line_total"]) for i in r["items"]] == [
        ("Bột giặt 3kg", 2, 327800), ("Cải ngọt", 0.699, 25900)]


def test_mcocr_layout_total_not_confused_with_cash_given():
    r = extract(MCOCR_STYLE)
    assert r["total"] == 33000            # không lấy "Tiền khách trả 50,000"
    assert r["date"] == "2020-08-16"
    assert r["items"][0]["name"] == "Bánh tipo salsa 360g NT"   # bỏ mã vạch
    assert r["payment_method"] is None


def test_qty_name_layout():
    r = extract("CAFE GÓC NHỎ\n15/11/2026 14:16\n2 x Bạc xỉu          70.000\n1 x Bánh mì que   15.000\nTHANH TOÁN:   85.000")
    assert [(i["name"], i["qty"], i["line_total"]) for i in r["items"]] == [("Bạc xỉu", 2, 70000), ("Bánh mì que", 1, 15000)]
    assert r["total"] == 85000 and r["category"] == "food_and_drink"
