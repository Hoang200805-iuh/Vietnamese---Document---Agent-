"""Ghép các khung chữ OCR thành dòng theo thứ tự đọc, giữ khoảng cách cột.

Hoá đơn là bố cục nhiều cột ("Bạc xỉu      2   35.000   70.000"): nếu chỉ nối text theo thứ tự
detector trả về thì số tiền bị tách khỏi tên món. Ở đây gom khung có cùng hàng ngang (dựa vào
tâm theo trục y và chiều cao chữ), sắp trái -> phải, chèn khoảng trắng tỉ lệ với khoảng cách.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class OCRLine:
    text: str
    box: list[list[float]]      # 4 điểm (x, y) theo ảnh gốc, chiều kim đồng hồ từ góc trên-trái
    det_score: float = 0.0
    rec_score: float = 0.0

    @property
    def cx(self) -> float:
        return float(np.mean([p[0] for p in self.box]))

    @property
    def cy(self) -> float:
        return float(np.mean([p[1] for p in self.box]))

    @property
    def height(self) -> float:
        b = np.asarray(self.box)
        return float((np.linalg.norm(b[0] - b[3]) + np.linalg.norm(b[1] - b[2])) / 2)

    @property
    def x0(self) -> float:
        return float(min(p[0] for p in self.box))

    @property
    def x1(self) -> float:
        return float(max(p[0] for p in self.box))

    def to_dict(self) -> dict:
        return asdict(self)


def _slope(ln: OCRLine) -> float:
    b = np.asarray(ln.box)
    dx = (b[1][0] - b[0][0] + b[2][0] - b[3][0]) / 2
    dy = (b[1][1] - b[0][1] + b[2][1] - b[3][1]) / 2
    return float(dy / dx) if abs(dx) > 1 else 0.0


def _local_slopes(lines: list[OCRLine], window: float = 4.0) -> dict[int, float]:
    """Độ nghiêng tin cậy cho từng khung: trung vị độ nghiêng của các khung DÀI (rộng ≥ 3× cao)
    nằm trong ±window dòng theo chiều dọc. Khung ngắn như "6" hay "8.000" đo nghiêng rất nhiễu."""
    wide = [l for l in lines if (l.x1 - l.x0) >= 3 * l.height]
    out = {}
    for ln in lines:
        near = [_slope(w) for w in wide if abs(w.cy - ln.cy) <= window * max(ln.height, 1)]
        out[id(ln)] = float(np.median(near)) if near else (_slope(ln) if ln in wide else 0.0)
    return out


def group_rows(lines: list[OCRLine], overlap: float = 0.5) -> list[list[OCRLine]]:
    """Gom khung chữ thành hàng.

    Ảnh chụp bị phối cảnh nên mỗi vùng nghiêng một kiểu: không so tâm y trực tiếp mà kéo dài
    đường chữ của khung "neo" (khung rộng nhất trong hàng, đo độ nghiêng chính xác nhất) tới vị trí
    x của khung đang xét, rồi so độ lệch y với overlap × chiều cao chữ.
    """
    slopes = _local_slopes(lines)
    rows: list[list[OCRLine]] = []
    for ln in sorted(lines, key=lambda l: l.cy):
        best, best_d = None, None
        for row in rows:
            anchor = max(row, key=lambda r: r.x1 - r.x0)
            y_pred = anchor.cy + slopes[id(anchor)] * (ln.cx - anchor.cx)
            d = abs(ln.cy - y_pred)
            if d < overlap * max(anchor.height, ln.height) and (best_d is None or d < best_d):
                best, best_d = row, d
        if best is not None:
            best.append(ln)
        else:
            rows.append([ln])
    return [sorted(r, key=lambda l: l.x0) for r in sorted(rows, key=lambda r: min(l.cy for l in r))]


def deskew_lines(lines: list[OCRLine], angle_deg: float) -> list[OCRLine]:
    """Xoay TOẠ ĐỘ khung chữ (không xoay ảnh) ngược góc nghiêng, quanh tâm các khung.
    Chỉ dùng cho việc gom hàng; text giữ nguyên."""
    if not lines or abs(angle_deg) < 0.5:
        return lines
    pts = np.array([p for l in lines for p in l.box], np.float64)
    c = pts.mean(axis=0)
    a = np.radians(-angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return [OCRLine(l.text, ((np.asarray(l.box) - c) @ rot.T + c).tolist(), l.det_score, l.rec_score) for l in lines]


def to_text(lines: list[OCRLine], char_w: float | None = None, angle_deg: float = 0.0) -> str:
    """Văn bản giữ bố cục: mỗi hàng 1 dòng, khoảng trắng giữa cột tỉ lệ với khoảng cách thật.
    angle_deg: góc nghiêng ước lượng của ảnh -> nắn thẳng toạ độ trước khi gom hàng."""
    if not lines:
        return ""
    lines = deskew_lines(lines, angle_deg)
    if char_w is None:  # ước lượng độ rộng 1 ký tự = trung vị (độ rộng khung / số ký tự)
        ws = [(l.x1 - l.x0) / max(len(l.text), 1) for l in lines if l.text]
        char_w = float(np.median(ws)) if ws else 10.0
    out = []
    for row in group_rows(lines):
        parts, cursor = [], None
        for ln in row:
            if cursor is not None:
                gap = max(1, min(12, int(round((ln.x0 - cursor) / max(char_w, 1)))))
                parts.append(" " * gap)
            parts.append(ln.text)
            cursor = ln.x1
        out.append("".join(parts).rstrip())
    return "\n".join(out)
