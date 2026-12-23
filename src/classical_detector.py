"""Classical debris detector (no neural networks).

Stage 1 - candidate generation
    * local background estimate per Lab channel with a large median filter
    * colour/brightness distance of every pixel to its local background
    * robust threshold (median + k * MAD) restricted to the water mask, optionally
      combined with an adaptive threshold on the grey image
    * morphological opening/closing, contour extraction and geometric filtering
      (area, solidity, aspect ratio)
    * MSER (maximally stable extremal regions) on the same difference map, which
      localises small objects much better than a single global threshold
    * duplicates removed with NMS, top-K kept by contrast

Stage 2 - verification
    * hand-crafted colour / HOG / GLCM features (see `features.py`)
    * RBF-SVM probability is used as the detection score
    * if no SVM has been trained yet, a contrast-based score is used instead
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .features import extract_batch, load_svm
from .utils import Detection, nms


@dataclass
class ClassicalConfig:
    bg_kernel_frac: float = 0.06   # median-filter size as a fraction of the image side
    mad_k: float = 4.0
    min_diff: float = 14.0
    use_adaptive: bool = True
    adaptive_block: int = 31
    adaptive_c: int = 12
    min_area_frac: float = 2e-5
    max_area_frac: float = 0.05
    min_solidity: float = 0.35
    max_aspect: float = 8.0
    water_erode: int = 3
    use_mser: bool = True
    mser_delta: int = 8
    mser_min_area: int = 12
    mser_max_area_frac: float = 0.01
    max_candidates: int = 300
    score_thr: float = 0.05
    nms_iou: float = 0.4


def difference_map(img: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    """Per-pixel Lab distance to the local water background."""
    h, w = img.shape[:2]
    k = max(3, int(cfg.bg_kernel_frac * max(h, w)) | 1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    bg = np.dstack([cv2.medianBlur(lab[..., i], k) for i in range(3)])
    d = lab.astype(np.float32) - bg.astype(np.float32)
    return np.sqrt(d[..., 0] ** 2 + 1.5 * d[..., 1] ** 2 + 1.5 * d[..., 2] ** 2)


def candidate_mask(img: np.ndarray, water: np.ndarray, cfg: ClassicalConfig) -> tuple[np.ndarray, np.ndarray, float]:
    diff = difference_map(img, cfg)
    if cfg.water_erode:
        water = cv2.erode(water, np.ones((3, 3), np.uint8), iterations=cfg.water_erode)
    inside = diff[water > 0]
    if inside.size == 0:
        return np.zeros(water.shape, np.uint8), diff, 0.0
    med = float(np.median(inside))
    mad = float(np.median(np.abs(inside - med))) * 1.4826
    thr = max(cfg.min_diff, med + cfg.mad_k * mad)
    binary = (diff > thr)
    if cfg.use_adaptive:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bright = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
                                       cfg.adaptive_block, -cfg.adaptive_c) > 0
        dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                     cfg.adaptive_block, cfg.adaptive_c) > 0
        binary |= (bright | dark) & (diff > 0.6 * thr)
    binary = (binary & (water > 0)).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return binary, diff, thr


def mser_candidates(diff: np.ndarray, water: np.ndarray, thr: float, cfg: ClassicalConfig) -> list[dict]:
    h, w = diff.shape
    inside = diff[water > 0]
    hi = float(np.percentile(inside, 99.5)) if inside.size else float(diff.max())
    g = np.clip(diff / max(hi, 1e-6) * 255, 0, 255).astype(np.uint8)
    mser = cv2.MSER_create(cfg.mser_delta, cfg.mser_min_area, int(cfg.mser_max_area_frac * h * w))
    regions, bboxes = mser.detectRegions(g)
    out = []
    for pts, (x, y, bw, bh) in zip(regions, bboxes):
        cx, cy = min(w - 1, x + bw // 2), min(h - 1, y + bh // 2)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if water[cy, cx] == 0 or aspect > cfg.max_aspect:
            continue
        hull = cv2.convexHull(pts.reshape(-1, 1, 2))
        contrast = float(diff[pts[:, 1], pts[:, 0]].mean()) / max(thr, 1e-6)
        out.append({"box": (float(x - 1), float(y - 1), float(x + bw + 1), float(y + bh + 1)),
                    "area": float(len(pts)), "solidity": len(pts) / (cv2.contourArea(hull) + 1e-6),
                    "aspect": aspect, "contrast": contrast, "contour": hull})
    return out


def _dedupe(cands: list[dict], iou_thr: float, top_k: int) -> list[dict]:
    if not cands:
        return cands
    rects = [[c["box"][0], c["box"][1], c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]] for c in cands]
    keep = cv2.dnn.NMSBoxes(rects, [max(0.0, c["contrast"]) for c in cands], 0.0, iou_thr)
    kept = [cands[i] for i in np.array(keep).ravel()]
    return sorted(kept, key=lambda c: c["contrast"], reverse=True)[:top_k]


def generate_candidates(img: np.ndarray, water: np.ndarray, cfg: ClassicalConfig | None = None) -> list[dict]:
    cfg = cfg or ClassicalConfig()
    binary, diff, thr = candidate_mask(img, water, cfg)
    h, w = img.shape[:2]
    area_img = h * w
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = mser_candidates(diff, water, thr, cfg) if cfg.use_mser else []
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg.min_area_frac * area_img or area > cfg.max_area_frac * area_img:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c)) + 1e-6
        solidity = area / hull_area
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if solidity < cfg.min_solidity or aspect > cfg.max_aspect:
            continue
        blob = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(blob, [c - [x, y]], -1, 255, cv2.FILLED)
        contrast = float(diff[y:y + bh, x:x + bw][blob > 0].mean()) / max(thr, 1e-6)
        cands.append({
            "box": (float(x - 2), float(y - 2), float(x + bw + 2), float(y + bh + 2)),
            "area": area, "solidity": solidity, "aspect": aspect, "contrast": contrast,
            "contour": c,
        })
    return _dedupe(cands, 0.7, cfg.max_candidates)


class ClassicalDebrisDetector:
    def __init__(self, cfg: ClassicalConfig | None = None, svm_path=None):
        self.cfg = cfg or ClassicalConfig()
        self.svm = load_svm(svm_path)

    @property
    def has_svm(self) -> bool:
        return self.svm is not None

    def detect(self, img: np.ndarray, water: np.ndarray) -> list[Detection]:
        """Return scored detections in `img` coordinates; each carries its blob contour in `extra`."""
        cands = generate_candidates(img, water, self.cfg)
        if not cands:
            return []
        if self.svm is not None:
            feats = extract_batch(img, [c["box"] for c in cands])
            scores = self.svm.predict_proba(feats)[:, 1]
        else:
            scores = np.array([1 - np.exp(-(c["contrast"] - 1.0) * 1.5) for c in cands]).clip(0.01, 0.99)
        dets = []
        for c, s in zip(cands, scores):
            if s < self.cfg.score_thr:
                continue
            dets.append(Detection(box=c["box"], score=float(s), source="classical",
                                  extra={"contour": c["contour"], "solidity": c["solidity"]}))
        return nms(dets, self.cfg.nms_iou)
