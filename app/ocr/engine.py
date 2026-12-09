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
from app.ocr.preprocess import box_angles, crop_quad, enhance_contrast, load_image, resize_max

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # bỏ bước dò mạng mỗi lần khởi tạo

VIETOCR_WEIGHTS = {
    "vgg_transformer": "https://vocr.vn/data/vietocr/vgg_transformer.pth",
    "vgg_seq2seq": "https://vocr.vn/data/vietocr/vgg_seq2seq.pth",
}
# SHA-256 của bản đã dùng cho mọi kết quả trong RESULTS.md
VIETOCR_SHA256 = {"vgg_transformer": "380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59"}


VIETOCR_CONFIG_DIR = Path(__file__).parent / "vietocr_config"


def load_vietocr_config(name: str) -> dict:
    """Giống vietocr Cfg.load_config_from_name (base.yml + <model>.yml) nhưng đọc file local."""
    import yaml
    files = {"vgg_transformer": "vgg-transformer.yml", "vgg_seq2seq": "vgg-seq2seq.yml"}
    cfg = yaml.safe_load((VIETOCR_CONFIG_DIR / "base.yml").read_text(encoding="utf-8"))
    cfg.update(yaml.safe_load((VIETOCR_CONFIG_DIR / files[name]).read_text(encoding="utf-8")))
    return cfg


@dataclass
class OCRConfig:
    det_model: str = "PP-OCRv5_mobile_det"   # server_det chậm ~10x trên CPU mà không tốt hơn rõ rệt
    rec_model: str = "vgg_transformer"       # chính xác hơn; vgg_seq2seq nhanh hơn
    max_side: int = 1600
    clahe: bool = True
    min_box_height: int = 8
    max_box_height_ratio: float = 3.5        # khung cao hơn 3.5× chiều cao chữ trung vị -> loại
    batch_size: int = 32


def _quad_height(p: np.ndarray) -> float:
    return float((np.linalg.norm(p[0] - p[3]) + np.linalg.norm(p[1] - p[2])) / 2) if len(p) == 4 else float(np.ptp(p[:, 1]))


@dataclass
class OCRResult:
    lines: list[OCRLine]
    text: str
    width: int
    height: int
    angle: float = 0.0                       # góc nghiêng ước lượng của ảnh (độ), chỉ để ghi nhận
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
            import torch  # noqa: F401 — nạp torch TRƯỚC paddle: ngược lại DLL xung đột trên Windows (segfault ở VietOCR)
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
            # cấu hình đóng gói sẵn trong repo (bản sao từ github.com/pbcquoc/vietocr, Apache-2.0):
            # load_config_from_name tải từ vocr.vn, nơi chứng chỉ HTTPS đã hết hạn -> OCR ảnh mới bị lỗi SSL
            cfg = Cfg(load_vietocr_config(self.cfg.rec_model))
            cfg["weights"] = str(self._weights_path())
            cfg["cnn"]["pretrained"] = False
            cfg["device"] = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self._rec = Predictor(cfg)
        return self._rec

    def _weights_path(self) -> Path:
        """Trọng số VietOCR trong .cache/models/. Chưa có thì tải (URL đổi được qua VIETOCR_WEIGHTS_URL, vd. bản
        mirror vì chứng chỉ HTTPS của vocr.vn đã hết hạn) và KIỂM TRA SHA-256 trước khi dùng."""
        import hashlib
        path = CACHE_DIR / "models" / f"vietocr_{self.cfg.rec_model}.pth"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(os.environ.get("VIETOCR_WEIGHTS_URL") or VIETOCR_WEIGHTS[self.cfg.rec_model], tmp)
            want = VIETOCR_SHA256.get(self.cfg.rec_model)
            got = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if want and got != want:
                tmp.unlink()
                raise RuntimeError(f"Trọng số VietOCR sai SHA-256 ({got[:12]}… ≠ {want[:12]}…): file tải về không đúng")
            tmp.replace(path)
        return path

    # ---- các bước
    def _detect(self, img: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        r = list(self.det.predict(img))[0]
        polys = [np.asarray(p, np.float32).reshape(-1, 2) for p in r["dt_polys"]]
        scores = [float(s) for s in r["dt_scores"]]
        heights = [_quad_height(p) for p in polys]
        med_h = float(np.median(heights)) if heights else 0.0
        # bỏ khung quá thấp (nhiễu) và khung cao bất thường (mép giấy, bóng đổ bị nhận nhầm là chữ)
        keep = [i for i, h in enumerate(heights)
                if h >= self.cfg.min_box_height and (med_h == 0 or h <= self.cfg.max_box_height_ratio * med_h)]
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
        key = make_key("ocr-v4", file_hash(image_path), asdict(self.cfg))
        if self.cache and (hit := self.cache.get(key)):
            return OCRResult.from_dict(hit)

        t0 = time.perf_counter()
        img, scale = resize_max(load_image(image_path), self.cfg.max_side)
        if self.cfg.clahe:
            img = enhance_contrast(img)
        t1 = time.perf_counter()
        polys, scores = self._detect(img)
        # Không xoay ảnh rồi phát hiện lại: viền trắng sinh ra khi xoay bị detector nhận nhầm là chữ
        # và làm mất dòng (đã kiểm chứng trên ảnh nghiêng 12°). Thay vào đó: crop_quad nắn thẳng
        # TỪNG dòng, còn layout.group_rows dùng độ nghiêng cục bộ khi gom hàng. Góc chỉ để ghi nhận.
        angles = box_angles(polys)
        angle = float(np.median(angles)) if len(angles) >= 3 else 0.0
        t2 = time.perf_counter()

        texts, probs = self._recognize(img, polys) if polys else ([], [])
        t3 = time.perf_counter()

        lines = [OCRLine(text=t.strip(), box=p.round(1).tolist(), det_score=round(s, 4), rec_score=round(pr, 4))
                 for t, p, s, pr in zip(texts, polys, scores, probs) if t.strip()]
        res = OCRResult(
            lines=lines, text=to_text(lines, angle_deg=angle), width=img.shape[1], height=img.shape[0], angle=round(angle, 2),
            timings={"preprocess": round(t1 - t0, 3), "detect": round(t2 - t1, 3),
                     "recognize": round(t3 - t2, 3), "total": round(t3 - t0, 3)},
        )
        if self.cache:
            self.cache.set(key, res.to_dict())
        return res
