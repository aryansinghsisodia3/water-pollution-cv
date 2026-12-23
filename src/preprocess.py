"""Image preprocessing: resizing, glare removal, CLAHE contrast enhancement and denoising.

Water images suffer from specular sun glints and low contrast (haze, turbid water).
Each step can be toggled so the ablation study in `evaluate.py` can measure its effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    max_side: int = 1024
    remove_glare: bool = True
    glare_v_thresh: int = 235      # HSV value above which a pixel may be a glint
    glare_s_thresh: int = 40       # glints are bright AND nearly colourless
    glare_max_fraction: float = 0.15  # skip inpainting if "glare" covers too much (e.g. white sky)
    glare_max_blob: float = 4e-5      # only tiny sparkles are glints; bigger blobs are sky or white debris
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    denoise: bool = True


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img, 1.0
    out = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return out, scale


def glare_mask(img: np.ndarray, v_thresh: int = 235, s_thresh: int = 40, max_blob: float = 4e-5) -> np.ndarray:
    """Specular glints: small, very bright, low-saturation blobs, slightly dilated.

    Large bright regions (overcast sky, white styrofoam, foam) are deliberately kept,
    otherwise inpainting would erase exactly the debris we want to detect.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] >= v_thresh) & (hsv[..., 1] <= s_thresh)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= max(4, max_blob * mask.size)
    mask = np.where(small[labels], 255, 0).astype(np.uint8)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def remove_glare(img: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, np.ndarray]:
    mask = glare_mask(img, cfg.glare_v_thresh, cfg.glare_s_thresh, cfg.glare_max_blob)
    frac = mask.mean() / 255.0
    if frac == 0 or frac > cfg.glare_max_fraction:
        return img, np.zeros_like(mask)
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA), mask


def apply_clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE on the L channel of Lab so colours (important for algae/oil) are preserved."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray) -> np.ndarray:
    """Edge-preserving bilateral filter: smooths ripples while keeping object boundaries."""
    return cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=7)


def preprocess(img: np.ndarray, cfg: PreprocessConfig | None = None) -> dict:
    """Run the full preprocessing chain.

    Returns a dict with the processed image, the resize scale and the glare mask.
    `deglared` (glare-inpainted only) is for colour-based segmentation: CLAHE equalises
    lightness locally, which flattens the darkness / chroma cues of oil and algae.
    """
    cfg = cfg or PreprocessConfig()
    out, scale = resize_max_side(img, cfg.max_side)
    resized = out.copy()
    gmask = np.zeros(out.shape[:2], np.uint8)
    if cfg.remove_glare:
        out, gmask = remove_glare(out, cfg)
    deglared = out
    if cfg.clahe:
        out = apply_clahe(out, cfg.clahe_clip, cfg.clahe_tile)
    if cfg.denoise:
        out = denoise(out)
    return {"image": out, "resized": resized, "deglared": deglared, "scale": scale, "glare_mask": gmask}
