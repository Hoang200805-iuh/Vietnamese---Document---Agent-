"""Gom khung chữ OCR thành hàng (không cần model, chỉ dùng toạ độ)."""
import math

from app.ocr.layout import OCRLine, to_text


def box(x, y, w, h=20, angle_deg=0.0):
    """Khung chữ nghiêng angle_deg quanh góc trên-trái."""
    a = math.radians(angle_deg)
    dx, dy = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    p0 = (x, y)
    p1 = (x + w * dx[0], y + w * dx[1])
    p2 = (p1[0] + h * dy[0], p1[1] + h * dy[1])
    p3 = (x + h * dy[0], y + h * dy[1])
    return [list(p0), list(p1), list(p2), list(p3)]


def line(text, x, y, w, angle=0.0):
    return OCRLine(text=text, box=box(x, y, w, angle_deg=angle))


def test_columns_joined_in_reading_order():
    lines = [line("70.000", 400, 102, 70), line("Bạc xỉu", 10, 100, 80), line("2", 250, 101, 10),
             line("Bánh mì", 10, 130, 80), line("15.000", 400, 131, 70)]
    rows = to_text(lines).splitlines()
    assert rows[0].split() == ["Bạc", "xỉu", "2", "70.000"]
    assert rows[1].split() == ["Bánh", "mì", "15.000"]


def test_tilted_receipt_keeps_rows():
    # ảnh nghiêng 6°: số tiền bên phải nằm thấp hơn tên món ~40px, gần bằng 2 dòng nếu chỉ so y
    t = math.tan(math.radians(6))
    lines = []
    for i, (name, money) in enumerate([("Phở bò", "50.000"), ("Trà đá", "6.000"), ("TỔNG CỘNG", "56.000")]):
        y = 100 + i * 30
        lines.append(line(name, 10, y, 150, angle=6))
        lines.append(line(money, 400, y + 390 * t, 70, angle=6))
    rows = to_text(lines).splitlines()
    assert [r.split()[-1] for r in rows] == ["50.000", "6.000", "56.000"]


def test_empty():
    assert to_text([]) == ""
