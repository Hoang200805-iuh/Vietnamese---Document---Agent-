"""OCR tiếng Việt cho hoá đơn: PaddleOCR (phát hiện dòng chữ, CPU) + VietOCR (nhận dạng, GPU nếu có).

    from app.ocr.engine import OCREngine
    ocr = OCREngine()
    res = ocr.run("data/synth/images/synth_0001.jpg")
    print(res.text)            # văn bản giữ bố cục cột, theo thứ tự đọc
    res.lines                  # từng dòng: text + toạ độ 4 điểm + độ tin cậy

Kết quả được cache theo hash(ảnh + cấu hình) trong .cache/ocr/.
"""
from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from app.cache import CACHE_DIR, JsonCache, file_hash, make_key
from app.ocr.layout import OCRLine, to_text
from app.ocr.preprocess import box_angles, crop_quad, enhance_contrast, load_image, resize_max, rotate

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # bỏ bước dò mạng mỗi lần khởi tạo

VIETOCR_WEIGHTS = {
    "vgg_transformer": "https://vocr.vn/data/vietocr/vgg_transformer.pth",
    "vgg_seq2seq": "https://vocr.vn/data/vietocr/vgg_seq2seq.pth",
}


@dataclass
class OCRConfig:
    det_model: str = "PP-OCRv5_mobile_det"   # server_det chậm ~10x trên CPU mà không tốt hơn rõ rệt
    rec_model: str = "vgg_transformer"       # chính xác hơn; vgg_seq2seq nhanh hơn
    max_side: int = 1600
    clahe: bool = True
    deskew_min_deg: float = 1.5              # nghiêng hơn ngưỡng này thì xoay thẳng rồi phát hiện lại
    min_box_height: int = 8
    batch_size: int = 32


@dataclass
class OCRResult:
    lines: list[OCRLine]
    text: str
    width: int
    height: int
    angle: float = 0.0                       # góc đã xoay thẳng (độ)
    timings: dict = field(default_factory=dict)
    cached: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("cached")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "OCRResult":
        return cls(lines=[OCRLine(**l) for l in d["lines"]], text=d["text"], width=d["width"],
                   height=d["height"], angle=d.get("angle", 0.0), timings=d.get("timings", {}), cached=True)


class OCREngine:
    def __init__(self, config: OCRConfig | None = None, device: str | None = None, use_cache: bool = True):
        self.cfg = config or OCRConfig()
        self.device = device
        self.cache = JsonCache("ocr") if use_cache else None
        self._det = self._rec = None

    # ---- nạp model khi cần (tránh tốn vài giây nếu mọi ảnh đã có trong cache)
    @property
    def det(self):
        if self._det is None:
            from paddleocr import TextDetection
            # enable_mkldnn=False: Paddle 3.3 CPU trên Windows lỗi oneDNN với model định dạng PIR
            self._det = TextDetection(model_name=self.cfg.det_model, device="cpu", enable_mkldnn=False)
        return self._det

    @property
    def rec(self):
        if self._rec is None:
            import torch
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor
            cfg = Cfg.load_config_from_name(self.cfg.rec_model)
            cfg["weights"] = str(self._weights_path())
            cfg["cnn"]["pretrained"] = False
            cfg["device"] = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self._rec = Predictor(cfg)
        return self._rec

    def _weights_path(self) -> Path:
        path = CACHE_DIR / "models" / f"vietocr_{self.cfg.rec_model}.pth"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(VIETOCR_WEIGHTS[self.cfg.rec_model], tmp)
            tmp.replace(path)
        return path

    # ---- các bước
    def _detect(self, img: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        r = list(self.det.predict(img))[0]
        polys = [np.asarray(p, np.float32).reshape(-1, 2) for p in r["dt_polys"]]
        scores = [float(s) for s in r["dt_scores"]]
        keep = [i for i, p in enumerate(polys) if np.ptp(p[:, 1]) >= self.cfg.min_box_height]
        return [polys[i] for i in keep], [scores[i] for i in keep]

    def _recognize(self, img: np.ndarray, polys: list[np.ndarray]) -> tuple[list[str], list[float]]:
        from PIL import Image
        crops = [Image.fromarray(crop_quad(img, p)[:, :, ::-1]) for p in polys]
        texts, probs = [], []
        for i in range(0, len(crops), self.cfg.batch_size):
            t, p = self.rec.predict_batch(crops[i:i + self.cfg.batch_size], return_prob=True)
            texts += t
            probs += [float(x) for x in p]
        return texts, probs

    def run(self, image_path: str | Path) -> OCRResult:
        key = make_key("ocr-v1", file_hash(image_path), asdict(self.cfg))
        if self.cache and (hit := self.cache.get(key)):
            return OCRResult.from_dict(hit)

        t0 = time.perf_counter()
        img, scale = resize_max(load_image(image_path), self.cfg.max_side)
        if self.cfg.clahe:
            img = enhance_contrast(img)
        t1 = time.perf_counter()
        polys, scores = self._detect(img)

        # xoay thẳng: góc trung vị của các dòng chữ dài
        angles = box_angles(polys)
        angle = float(np.median(angles)) if len(angles) >= 3 else 0.0
        if abs(angle) >= self.cfg.deskew_min_deg:
            img = rotate(img, angle)
            polys, scores = self._detect(img)
        else:
            angle = 0.0
        t2 = time.perf_counter()

        texts, probs = self._recognize(img, polys) if polys else ([], [])
        t3 = time.perf_counter()

        lines = [OCRLine(text=t.strip(), box=p.round(1).tolist(), det_score=round(s, 4), rec_score=round(pr, 4))
                 for t, p, s, pr in zip(texts, polys, scores, probs) if t.strip()]
        res = OCRResult(
            lines=lines, text=to_text(lines), width=img.shape[1], height=img.shape[0], angle=round(angle, 2),
            timings={"preprocess": round(t1 - t0, 3), "detect": round(t2 - t1, 3),
                     "recognize": round(t3 - t2, 3), "total": round(t3 - t0, 3)},
        )
        if self.cache:
            self.cache.set(key, res.to_dict())
        return res
