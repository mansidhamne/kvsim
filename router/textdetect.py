"""Does an image hold text a reader needs? Downscaling those costs accuracy (TextVQA: -5.8 points
at 384 tokens vs about -1 on charts and photos), so a content-aware cap leaves them alone.

Text detection only (PaddleOCR's DBNet through rapidocr-onnxruntime, CPU), no recognition:
score = share of the image covered by detected text boxes, on a copy at most 640 px a side.
"""
from __future__ import annotations

import numpy as np

_engine = None


def text_area_frac(img) -> float:
    """img: PIL image. -> fraction of the image area inside detected text boxes (0..1)."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    im = img.convert("RGB")
    im.thumbnail((640, 640))
    boxes, _ = _engine.text_detector(np.asarray(im)[:, :, ::-1].copy())
    if boxes is None or not len(boxes):
        return 0.0
    b = np.asarray(boxes, dtype=float)                       # (n, 4, 2) quads
    x, y = b[..., 0], b[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1), axis=1))
    return float(min(1.0, area.sum() / (im.size[0] * im.size[1])))
