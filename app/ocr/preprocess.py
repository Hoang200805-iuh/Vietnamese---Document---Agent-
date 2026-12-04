"""Tiền xử lý ảnh hoá đơn trước OCR: đọc đúng chiều (EXIF), thu nhỏ, tăng tương phản, xoay thẳng."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path: str | Path) -> np.ndarray:
    """Đọc ảnh -> BGR uint8, đã xoay theo EXIF (ảnh điện thoại hay bị lưu nằm ngang)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def resize_max(img: np.ndarray, max_side: int = 1600, max_upscale: float = 2.0) -> tuple[np.ndarray, float]:
    """Đưa cạnh dài về max_side: thu nhỏ ảnh lớn, PHÓNG TO ảnh nhỏ (tối đa max_upscale lần) —
    ảnh chụp xa/độ phân giải thấp có chữ chỉ ~10px, quá nhỏ để detector và VietOCR đọc ổn định."""
    h, w = img.shape[:2]
    s = min(max_side / max(h, w), max_upscale)
    if abs(s - 1) < 0.05:
        return img, 1.0
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=interp), s


def enhance_contrast(img: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """CLAHE trên kênh sáng: chữ in nhiệt bị phai rõ hơn, không làm cháy vùng sáng."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def box_angles(polys: list[np.ndarray]) -> list[float]:
    """Góc nghiêng (độ) của cạnh trên mỗi khung chữ, chỉ lấy khung đủ dài để đo chính xác."""
    out = []
    for p in polys:
        p = np.asarray(p, np.float32).reshape(-1, 2)
        if len(p) < 4:
            continue
        (x0, y0), (x1, y1) = p[0], p[1]
        if abs(x1 - x0) > 40:
            out.append(float(np.degrees(np.arctan2(y1 - y0, x1 - x0))))
    return out


def rotate(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Xoay ảnh quanh tâm, mở rộng khung để không cắt mất góc; nền trắng."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def crop_quad(img: np.ndarray, quad: np.ndarray, pad: float = 0.12) -> np.ndarray:
    """Cắt 1 dòng chữ theo tứ giác (đã nghiêng/phối cảnh) và nắn thẳng về hình chữ nhật."""
    q = np.asarray(quad, np.float32).reshape(-1, 2)
    if len(q) != 4:
        x, y, w, h = cv2.boundingRect(q)
        q = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    if w < 2 or h < 2:
        return img[0:1, 0:1]
    # nới khung 1 chút theo chiều cao để không mất dấu tiếng Việt (dấu nằm sát mép trên/dưới)
    up = (q[0] - q[3]) / max(np.linalg.norm(q[0] - q[3]), 1e-6) * h * pad
    side = (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6) * h * pad * 0.5
    q = np.float32([q[0] + up - side, q[1] + up + side, q[2] - up + side, q[3] - up - side])
    h2 = int(h * (1 + 2 * pad))
    w2 = int(w + h * pad)
    dst = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w2, h2),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
