"""Water region segmentation.

Pollution is measured relative to the visible water surface, so river banks, sky,
vegetation and boats must be excluded. Approach (unsupervised, no training needed):

1. Build a per-pixel feature vector: Lab colour + local texture (std of L).
2. K-means cluster the pixels of a downscaled image.
3. Water clusters = clusters that dominate a "seed" region (the bottom-centre of the
   frame, where cameras on banks / bridges / boats / drones almost always see water).
4. Morphological closing, keep the largest connected component, fill holes so that
   floating objects inside the water stay inside the mask.

The number of clusters sets the operating point: more clusters -> stricter mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class WaterMaskConfig:
    work_side: int = 256
    k: int = 6                    # enough clusters to separate banks/trees from their reflections
    seed_share: float = 0.25      # a cluster is "water" if it covers >= this share of the seed region
    min_fraction: float = 0.10    # fall back to the full frame if the mask is smaller than this
    texture_weight: float = 1.5


def _features(img: np.ndarray, texture_weight: float) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan = lab[..., 0]
    mean = cv2.blur(l_chan, (7, 7))
    sq = cv2.blur(l_chan * l_chan, (7, 7))
    std = np.sqrt(np.clip(sq - mean * mean, 0, None))
    feats = np.dstack([lab[..., 0] * 0.5, lab[..., 1], lab[..., 2], std * texture_weight])
    return feats.reshape(-1, 4)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def water_mask(img: np.ndarray, cfg: WaterMaskConfig | None = None) -> np.ndarray:
    """Return a uint8 mask (255 = water) with the same height/width as `img`."""
    cfg = cfg or WaterMaskConfig()
    h, w = img.shape[:2]
    scale = cfg.work_side / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    feats = _features(small, cfg.texture_weight)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, labels, _ = cv2.kmeans(feats, cfg.k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(sh, sw)

    seed = labels[int(sh * 0.6):, int(sw * 0.2):int(sw * 0.8)]
    counts = np.bincount(seed.ravel(), minlength=cfg.k) / max(seed.size, 1)
    water_ids = [i for i in range(cfg.k) if counts[i] >= cfg.seed_share] or [int(np.argmax(counts))]

    mask = np.isin(labels, water_ids).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = fill_holes(largest_component(mask))

    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if mask.mean() / 255.0 < cfg.min_fraction:
        return np.full((h, w), 255, np.uint8)
    return mask


STRICT = WaterMaskConfig()
LENIENT = WaterMaskConfig(k=4, seed_share=0.2)


def water_masks(img: np.ndarray, strict: WaterMaskConfig | None = None,
                lenient: WaterMaskConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two operating points of the same algorithm.

    strict  - few false "water" pixels (banks, trees excluded); used as the surface for
              oil/algae segmentation and as the Pollution-Index denominator.
    lenient - includes the far, reflective water band near the shore where most litter
              accumulates; used to gate debris candidates (the SVM rejects bank clutter).
    """
    s = water_mask(img, strict or STRICT)
    l = water_mask(img, lenient or LENIENT)
    return s, cv2.bitwise_or(s, l)
