"""Detection fusion and the Pollution Index.

Fusion (hybrid mode)
    * YOLO and classical boxes that overlap (IoU >= `match_iou`) are merged: YOLO's box is
      kept (it localises far better), the score gets a small agreement bonus and the
      classical blob contour is attached for a pixel-accurate debris mask.
    * Unmatched YOLO boxes are kept as they are.
    * Unmatched classical boxes are only kept when the SVM is confident
      (`classical_only_thr`) and are down-weighted so they rank *below* YOLO's
      detections: they add recall (objects YOLO missed) without displacing YOLO's
      ranking. Averaging boxes or boosting strongly cost ~0.15 mAP50 on the validation set.

Pollution Index
    PI = polluted water pixels / water pixels * 100, where polluted = debris blobs
    (or boxes) U oil mask U algae mask, all clipped to the water mask.

Severity:  Low < 5 %  <=  Medium < 15 %  <=  High
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .utils import Detection, iou, nms

SEVERITY_LEVELS = (("Low", 5.0), ("Medium", 15.0), ("High", float("inf")))


@dataclass
class FusionConfig:
    match_iou: float = 0.3
    agree_boost: float = 0.05
    classical_only_thr: float = 0.85
    classical_only_weight: float = 0.1
    nms_iou: float = 0.5


def fuse_detections(yolo: list[Detection], classical: list[Detection], cfg: FusionConfig | None = None) -> list[Detection]:
    cfg = cfg or FusionConfig()
    used = set()
    fused: list[Detection] = []
    for y in yolo:
        best_j, best_iou = -1, 0.0
        for j, c in enumerate(classical):
            if j in used:
                continue
            o = iou(y.box, c.box)
            if o > best_iou:
                best_j, best_iou = j, o
        if best_j >= 0 and best_iou >= cfg.match_iou:
            c = classical[best_j]
            used.add(best_j)
            fused.append(Detection(box=y.box, score=min(1.0, y.score + cfg.agree_boost * c.score), label=y.label,
                                   source="both", track_id=y.track_id, extra=c.extra))
        else:
            fused.append(y)
    for j, c in enumerate(classical):
        if j not in used and c.score >= cfg.classical_only_thr:
            fused.append(Detection(box=c.box, score=c.score * cfg.classical_only_weight, label="debris",
                                   source="classical", extra=c.extra))
    return nms(fused, cfg.nms_iou)


def debris_mask(shape: tuple[int, int], dets: list[Detection]) -> np.ndarray:
    """Pixel mask of debris: the classical blob contour when available, else the box."""
    mask = np.zeros(shape, np.uint8)
    for d in dets:
        contour = d.extra.get("contour") if d.extra else None
        if contour is not None:
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        else:
            x1, y1, x2, y2 = (int(round(v)) for v in d.box)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, cv2.FILLED)
    return mask


def severity(index: float) -> str:
    for name, upper in SEVERITY_LEVELS:
        if index < upper:
            return name
    return SEVERITY_LEVELS[-1][0]


def pollution_index(water: np.ndarray, debris: np.ndarray, oil: np.ndarray, algae: np.ndarray) -> dict:
    w = water > 0
    water_px = int(w.sum())
    if water_px == 0:
        return {"index": 0.0, "severity": "Low", "debris_pct": 0.0, "oil_pct": 0.0, "algae_pct": 0.0,
                "water_pct_of_frame": 0.0}
    deb, o, a = (debris > 0) & w, (oil > 0) & w, (algae > 0) & w
    polluted = deb | o | a
    idx = 100.0 * polluted.sum() / water_px
    return {
        "index": round(float(idx), 2),
        "severity": severity(idx),
        "debris_pct": round(float(100.0 * deb.sum() / water_px), 2),
        "oil_pct": round(float(100.0 * o.sum() / water_px), 2),
        "algae_pct": round(float(100.0 * a.sum() / water_px), 2),
        "water_pct_of_frame": round(100.0 * water_px / w.size, 1),
    }
