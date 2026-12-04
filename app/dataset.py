"""Đọc bộ dữ liệu theo split: trả về (id, đường dẫn ảnh, nhãn Receipt hoặc None).

Vị trí theo nguồn (xác định bằng tiền tố id):
    synth_*  -> data/synth/images/, data/synth/labels/
    web_*    -> data/web/images/ (đã che), data/web/labels/
    real_*   -> data/real/images/, data/real/labels/
    mcocr_*  -> data/mcocr/images/, data/mcocr/labels/  (ảnh thật MC-OCR 2021, nhãn một phần)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.schemas import Receipt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE_DIRS = {"synth": DATA / "synth", "web": DATA / "web", "real": DATA / "real", "mcocr": DATA / "mcocr"}


@dataclass
class Sample:
    id: str
    source: str
    image_path: Path
    label_path: Path

    @property
    def has_label(self) -> bool:
        return self.label_path.exists()

    def _raw(self) -> dict:
        return json.loads(self.label_path.read_text(encoding="utf-8"))

    def load_label(self) -> Receipt:
        raw = self._raw()
        raw.pop("_meta", None)
        return Receipt.model_validate(raw)

    @property
    def annotated_fields(self) -> set[str] | None:
        """Nhãn một phần (vd. MC-OCR chỉ có merchant/date/total) khai báo trong _meta.annotated_fields.
        None = nhãn đầy đủ mọi trường. 'items' đại diện cho toàn bộ danh sách món."""
        meta = self._raw().get("_meta") or {}
        fields = meta.get("annotated_fields")
        return set(fields) if fields is not None else None


def sample_from_id(rid: str) -> Sample:
    source = rid.split("_", 1)[0]
    base = SOURCE_DIRS[source]
    return Sample(rid, source, base / "images" / f"{rid}.jpg", base / "labels" / f"{rid}.json")


def load_split(split: str, source: str | None = None) -> list[Sample]:
    """split: 'dev' | 'test'. Lọc theo nguồn nếu cần (vd. source='web' để lấy tập ảnh thật)."""
    ids = (DATA / split / "ids.txt").read_text(encoding="utf-8").split()
    samples = [sample_from_id(i) for i in ids]
    return [s for s in samples if source is None or s.source == source]
