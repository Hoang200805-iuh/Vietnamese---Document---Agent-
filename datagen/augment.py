"""Biến ảnh hoá đơn "sạch" thành ảnh giống chụp bằng điện thoại.

Mức độ khó: easy | medium | hard. Trả về (ảnh RGB, dict tham số đã dùng) để ghi manifest.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

LEVELS = {
    #            xoay(độ) phối cảnh nhàu(px) mờ(sigma) nhiễu  bóng   JPEG q      cạnh dài ảnh
    "easy":   dict(rot=2,  persp=0.02, crumple=1.5, blur=0.6, noise=3,  shadow=0.0, jpeg=(85, 95), size=(1400, 1800)),
    "medium": dict(rot=6,  persp=0.05, crumple=4,   blur=1.2, noise=6,  shadow=0.5, jpeg=(70, 90), size=(1100, 1600)),
    "hard":   dict(rot=12, persp=0.09, crumple=7,   blur=2.0, noise=10, shadow=0.8, jpeg=(50, 75), size=(900, 1300)),
}


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cells: int) -> np.ndarray:
    small = rng.standard_normal((max(2, h // cells), max(2, w // cells))).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 3)


def paper_texture(gray: np.ndarray, rng: np.random.Generator, thermal: bool) -> np.ndarray:
    """Giấy hơi ngả màu, mực in nhiệt không đều, có vệt phai dọc."""
    h, w = gray.shape
    ink = 1.0 - gray.astype(np.float32) / 255.0  # 1 = mực
    fade = 1.0 - 0.35 * np.clip(_smooth_noise(rng, h, w, 40) * 0.5 + 0.3, 0, 1) if thermal else 1.0
    if thermal and rng.random() < 0.5:  # vệt phai dọc của đầu in nhiệt
        x0 = rng.integers(0, w)
        band = np.exp(-((np.arange(w) - x0) ** 2) / (2 * rng.uniform(5, 25) ** 2))
        fade = fade * (1 - 0.6 * band[None, :])
    ink = ink * fade
    paper = np.array([rng.uniform(235, 252), rng.uniform(232, 250), rng.uniform(222, 245)], np.float32)
    ink_color = np.array([rng.uniform(10, 60)] * 3, np.float32)
    rgb = paper[None, None, :] * (1 - ink[..., None]) + ink_color[None, None, :] * ink[..., None]
    rgb += rng.normal(0, 2, rgb.shape)  # sợi giấy
    return np.clip(rgb, 0, 255).astype(np.uint8)


def crumple(img: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    if amp <= 0:
        return img
    h, w = img.shape[:2]
    dx = _smooth_noise(rng, h, w, 60) * amp
    dy = _smooth_noise(rng, h, w, 60) * amp
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(img, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # nếp gấp: vùng sáng/tối nhẹ theo đạo hàm của trường biến dạng
    shade = 1 + 0.035 * np.clip(cv2.Sobel(dx, cv2.CV_32F, 1, 0, ksize=5) / (amp * 4 + 1e-6), -1, 1)
    return np.clip(out * shade[..., None], 0, 255).astype(np.uint8)


def background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    kind = rng.choice(["wood", "table", "fabric", "dark"])
    base = {
        "wood": [rng.uniform(110, 170), rng.uniform(75, 120), rng.uniform(40, 80)],
        "table": [rng.uniform(170, 225)] * 3,
        "fabric": [rng.uniform(40, 200), rng.uniform(40, 200), rng.uniform(40, 200)],
        "dark": [rng.uniform(20, 60)] * 3,
    }[kind]
    bg = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
    if kind == "wood":
        stripes = np.sin(np.linspace(0, rng.uniform(20, 60), h))[:, None] + 0.5 * _smooth_noise(rng, h, w, 25)
        bg *= (1 + 0.12 * stripes[..., None])
    else:
        bg *= (1 + 0.06 * _smooth_noise(rng, h, w, 8)[..., None])
    return np.clip(bg + rng.normal(0, 4, bg.shape), 0, 255).astype(np.uint8)


def place_with_perspective(doc: np.ndarray, rng: np.random.Generator, rot: float, persp: float):
    h, w = doc.shape[:2]
    pad_x, pad_y = int(w * rng.uniform(0.08, 0.35)), int(h * rng.uniform(0.04, 0.15))
    H, W = h + 2 * pad_y, w + 2 * pad_x
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # xoay quanh tâm + lệch góc ngẫu nhiên (phối cảnh)
    ang = np.deg2rad(rng.uniform(-rot, rot))
    c, s = np.cos(ang), np.sin(ang)
    centered = src - [w / 2, h / 2]
    rotated = centered @ np.float32([[c, s], [-s, c]])
    jitter = rng.uniform(-persp, persp, (4, 2)) * [w, h]
    dst = (rotated + jitter + [W / 2, H / 2]).astype(np.float32)
    # đảm bảo hoá đơn nằm trọn trong khung
    mn, mx = dst.min(0), dst.max(0)
    scale = min(1.0, (W - 10) / (mx[0] - mn[0]), (H - 10) / (mx[1] - mn[1]))
    dst = (dst - (mn + mx) / 2) * scale + [W / 2, H / 2]
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg = background(rng, H, W)
    warped = cv2.warpPerspective(doc, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))
    # bóng đổ mềm của tờ giấy lên mặt bàn
    shadow = cv2.GaussianBlur(cv2.warpAffine(mask, np.float32([[1, 0, 6], [0, 1, 8]]), (W, H)), (0, 0), 8)
    bgf = bg.astype(np.float32) * (1 - 0.35 * shadow[..., None])
    out = bgf * (1 - mask[..., None]) + warped.astype(np.float32) * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), float(np.rad2deg(ang))


def lighting(img: np.ndarray, rng: np.random.Generator, shadow_p: float) -> np.ndarray:
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    # ánh sáng lệch một phía
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    a = rng.uniform(0, 2 * np.pi)
    grad = 1 + rng.uniform(0.05, 0.25) * (np.cos(a) * gx + np.sin(a) * gy)
    f *= grad[..., None]
    # bóng tay/điện thoại: đa giác tối mềm
    if rng.random() < shadow_p:
        pts = np.array([[rng.integers(-w // 3, w), rng.integers(-h // 3, h)] for _ in range(4)], np.int32)
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(15, 40))
        f *= (1 - rng.uniform(0.25, 0.5) * m)[..., None]
    # tông màu ấm/lạnh nhẹ
    f *= np.array([rng.uniform(0.92, 1.05), 1.0, rng.uniform(0.92, 1.05)], np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def augment(clean: Image.Image, rng: np.random.Generator, level: str, thermal: bool):
    cfg = LEVELS[level]
    gray = np.array(clean.convert("L"))
    doc = paper_texture(gray, rng, thermal)
    doc = crumple(doc, rng, rng.uniform(0, cfg["crumple"]))
    img, angle = place_with_perspective(doc, rng, cfg["rot"], cfg["persp"])
    img = lighting(img, rng, cfg["shadow"])
    sigma = rng.uniform(0, cfg["blur"])
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    motion = level != "easy" and rng.random() < 0.25
    if motion:  # rung tay
        k = int(rng.integers(3, 8 if level == "medium" else 12))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1 / k
        rot = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(kernel, rot, (k, k)))
    img = np.clip(img.astype(np.float32) + rng.normal(0, cfg["noise"] * rng.uniform(0.3, 1), img.shape), 0, 255)
    img = img.astype(np.uint8)
    # thu/phóng về độ phân giải kiểu ảnh điện thoại
    long_side = int(rng.integers(*cfg["size"]))
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    quality = int(rng.integers(*cfg["jpeg"]))
    params = {"level": level, "angle": round(angle, 2), "blur_sigma": round(float(sigma), 2),
              "motion_blur": bool(motion), "jpeg_quality": quality, "long_side": long_side}
    return Image.fromarray(img), params
