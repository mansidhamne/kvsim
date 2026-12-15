"""Does an image hold text a reader needs? Downscaling those costs accuracy (TextVQA: -5.8 points
at 384 tokens vs about -1 on charts and photos), so a content-aware cap leaves them alone.

Text detection only (PaddleOCR's DBNet through rapidocr-onnxruntime, CPU), no recognition:
score = share of the image covered by detected text boxes, on a copy at most 640 px a side.
"""
from __future__ import annotations

import numpy as np

_engine = None


def _boxes(img, max_side: int):
    """-> (quads (n, 4, 2) in this copy's pixels, the copy) for img shrunk to <= max_side."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    boxes, _ = _engine.text_detector(np.asarray(im)[:, :, ::-1].copy())
    if boxes is None or not len(boxes):
        return np.zeros((0, 4, 2)), im
    return np.asarray(boxes, dtype=float), im


def text_heights(img, max_side: int = 2048) -> list[float]:
    """Height in ORIGINAL pixels of every detected text line (short side of its box).
    Downscaling by s makes a line s times shorter: below ~8-10 px a 2B VLM stops reading it."""
    b, im = _boxes(img, max_side)
    k = img.size[0] / im.size[0]
    sides = np.linalg.norm(np.roll(b, -1, 1) - b, axis=2)    # (n, 4) edge lengths
    return [float(k * min(r[0], r[1])) for r in sides]


def text_area_frac(img) -> float:
    """img: PIL image. -> fraction of the image area inside detected text boxes (0..1)."""
    b, im = _boxes(img, 640)
    if not len(b):
        return 0.0
    x, y = b[..., 0], b[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1), axis=1))
    return float(min(1.0, area.sum() / (im.size[0] * im.size[1])))
