"""Colour/texture segmentation of algae and oil on the water surface.

Algae / scum
    Green hue band in HSV (OpenCV hue 30-90) with sufficient saturation, confirmed by
    the normalised excess-green index ExG = (2G - R - B) / (R + G + B). Green
    *reflections* of trees have the same colour statistics, so a mirror-geometry test
    removes pixels whose reflection partner above the shoreline is also green.

Oil
    Two cues, because oil appears in two ways:
    *     rainbow sheen  - thin-film interference gives many different hues in a small
      neighbourhood -> high *circular* variance of the Lab hue angle, weighted by
      chroma (so grey, noisy pixels do not vote) and computed at two window sizes
    * dark slick     - oil dampens capillary waves, so slicks are darker than the
      surrounding water AND smoother: low Gabor energy and high GLCM homogeneity

All computation runs at a reduced working resolution; masks are upsampled at the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


@dataclass
class OilAlgaeConfig:
    work_side: int = 512
    # algae
    algae_h: tuple[int, int] = (30, 90)
    algae_s_min: int = 50
    algae_v_min: int = 40
    exg_min: float = 0.06
    # oil sheen
    sheen_windows: tuple[int, ...] = (15, 31, 61)
    sheen_hue_var: float = 0.4
    sheen_chroma_min: float = 4.0
    sheen_v_min: int = 50
    # dark slick
    dark_delta_l: float = 20.0
    slick_s_max_rel: float = 1.0   # slick saturation must not exceed the water median
    gabor_rel_max: float = 0.55
    glcm_block: int = 16
    homog_rel_min: float = 1.05
    # cleanup
    min_region_frac: float = 0.002
    min_surface_overlap: float = 0.3  # a region must lie at least this much on the open-water surface
    algae_use_search: bool = False    # green banks connect to the water through their reflections
    oil_use_search: bool = True
    suppress_reflections: bool = True
    mirror_tol: int = 3
    # without a confident mirror shoreline, use the water-mask top as the axis; off by default because
    # that axis is unreliable and erased real blooms (real-photo algae coverage 37 % -> 26 %)
    mirror_fallback_to_mask: bool = False


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _clean(mask: np.ndarray, min_area: int, open_k: int = 5, close_k: int = 9) -> np.ndarray:
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    return remove_small(mask, min_area)


# --------------------------------------------------------------------------- algae


def exg_index(img: np.ndarray) -> np.ndarray:
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    return (2 * g - r - b) / (r + g + b + 1e-6)


def algae_mask(img: np.ndarray, water: np.ndarray, cfg: OilAlgaeConfig) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    exg = exg_index(img)
    green = (h >= cfg.algae_h[0]) & (h <= cfg.algae_h[1]) & (s >= cfg.algae_s_min) & (v >= cfg.algae_v_min)
    mask = (green & (exg >= cfg.exg_min) & (water > 0)).astype(np.uint8) * 255
    return mask, exg


def suppress_mirror_reflections(img: np.ndarray, mask: np.ndarray, water: np.ndarray, cfg: OilAlgaeConfig,
                                shoreline: np.ndarray | None = None) -> np.ndarray:
    """Remove green pixels that are explained by a mirror reflection of green banks/trees.

    Planar-mirror geometry: a point d rows below the shoreline reflects the scene d rows
    above it; if the mirrored pixel is green too, the "algae" is most likely the reflection
    of vegetation. The shoreline (row per column) comes from `reflection.mirror_axis` when
    the scene has a reliable mirror, otherwise from the top of the water mask.
    Trade-off: true blooms directly below green trees are suppressed as well.
    """
    h, w = mask.shape
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= cfg.algae_h[0]) & (hsv[..., 0] <= cfg.algae_h[1]) & (exg_index(img) > cfg.exg_min / 2))
    k = 2 * cfg.mirror_tol + 1
    green = cv2.dilate(green.astype(np.uint8), np.ones((k, k), np.uint8))
    if shoreline is not None:
        shore = np.interp(np.arange(w), np.linspace(0, w - 1, len(shoreline)), shoreline).astype(np.float32)
    else:
        has_water = (water > 0).any(axis=0)
        shore = np.where(has_water, np.argmax(water > 0, axis=0), h).astype(np.float32)
        if w >= 5:
            shore = cv2.medianBlur(shore.reshape(1, -1), 5).ravel()
    ys, xs = np.nonzero(mask)
    ym = (2 * shore[xs] - ys).astype(int)
    valid = (ym >= 0) & (ym < h) & (ys >= shore[xs])
    reflected = np.zeros(len(ys), bool)
    reflected[valid] = green[ym[valid], xs[valid]] > 0
    out = mask.copy()
    out[ys[reflected], xs[reflected]] = 0
    return out


# --------------------------------------------------------------------------- oil


def chroma_hue_variance(img: np.ndarray, windows=(15, 31)) -> tuple[np.ndarray, np.ndarray]:
    """Chroma-weighted circular variance of the Lab hue angle (0 = one hue, 1 = all hues).

    a*/b* are smoothed first so sensor noise on grey water does not look like a rainbow.
    Returns (max variance over window sizes, local mean chroma).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = cv2.GaussianBlur(lab[..., 1] - 128.0, (0, 0), 2)
    b = cv2.GaussianBlur(lab[..., 2] - 128.0, (0, 0), 2)
    chroma = np.sqrt(a * a + b * b) + 1e-6
    var = np.zeros_like(chroma)
    for win in windows:
        sum_w = cv2.blur(chroma, (win, win)) + 1e-6
        rc = cv2.blur(a, (win, win)) / sum_w     # chroma * cos(theta) == a
        rs = cv2.blur(b, (win, win)) / sum_w     # chroma * sin(theta) == b
        var = np.maximum(var, 1.0 - np.sqrt(rc * rc + rs * rs))
    return var, cv2.blur(chroma, (windows[0], windows[0]))


def gabor_energy(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32) / 255.0
    energy = np.zeros_like(g)
    for theta in np.arange(0, np.pi, np.pi / 4):
        for lambd in (6.0, 12.0):
            kern = cv2.getGaborKernel((21, 21), sigma=lambd / 2, theta=theta, lambd=lambd, gamma=0.5, psi=0)
            kern -= kern.mean()
            resp = cv2.filter2D(g, cv2.CV_32F, kern)
            energy += resp * resp
    return cv2.GaussianBlur(energy, (0, 0), 5)


def glcm_homogeneity_map(gray: np.ndarray, block: int) -> np.ndarray:
    h, w = gray.shape
    q = (gray // 8).astype(np.uint8)
    gh, gw = max(1, h // block), max(1, w // block)
    out = np.zeros((gh, gw), np.float32)
    for i in range(gh):
        for j in range(gw):
            patch = q[i * block:(i + 1) * block, j * block:(j + 1) * block]
            glcm = graycomatrix(patch, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
            out[i, j] = graycoprops(glcm, "homogeneity").mean()
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def oil_mask(img: np.ndarray, water: np.ndarray, cfg: OilAlgaeConfig,
             search: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """`water` provides the reference (clean-water) statistics, `search` the area to label."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab_l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    inside = water > 0
    region = (search > 0) if search is not None else inside

    hue_var, chroma = chroma_hue_variance(img, cfg.sheen_windows)
    s, v = hsv[..., 1], hsv[..., 2]
    sheen = (hue_var >= cfg.sheen_hue_var) & (chroma >= cfg.sheen_chroma_min) & (v >= cfg.sheen_v_min)

    energy = gabor_energy(gray)
    homog = glcm_homogeneity_map(gray, cfg.glcm_block)
    ref = inside if inside.any() else np.ones_like(inside)
    l_ref = float(np.median(lab_l[ref]))
    e_ref = float(np.median(energy[ref])) + 1e-9
    h_ref = float(np.median(homog[ref])) + 1e-9
    s_ref = float(np.median(s[ref]))
    l_blur = cv2.GaussianBlur(lab_l, (0, 0), 3)
    s_blur = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 3)
    dark = (l_blur < (l_ref - cfg.dark_delta_l)) & (s_blur <= s_ref * cfg.slick_s_max_rel + 10)
    smooth = (energy / e_ref < cfg.gabor_rel_max) & (homog / h_ref > cfg.homog_rel_min)
    slick = dark & smooth

    mask = ((sheen | slick) & region).astype(np.uint8) * 255
    maps = {"hue_variance": hue_var, "gabor_energy": energy / e_ref, "glcm_homogeneity": homog / h_ref,
            "sheen": sheen.astype(np.uint8) * 255, "slick": slick.astype(np.uint8) * 255}
    return mask, maps


# --------------------------------------------------------------------------- combined


def keep_on_surface(mask: np.ndarray, surface: np.ndarray, min_overlap: float) -> np.ndarray:
    """Drop connected regions that mostly lie outside the open-water surface (e.g. green banks)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    on = np.bincount(labels[surface > 0].ravel(), minlength=n)
    keep = np.zeros(n, bool)
    keep[1:] = on[1:] >= min_overlap * stats[1:, cv2.CC_STAT_AREA]
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def segment_oil_algae(img: np.ndarray, water: np.ndarray, cfg: OilAlgaeConfig | None = None,
                      exclude: np.ndarray | None = None, search: np.ndarray | None = None,
                      shoreline: np.ndarray | None = None) -> dict:
    """Return full-resolution `oil` and `algae` masks (uint8, 255 = polluted) and debug maps.

    `water` is the (strict) open-water surface used for reference statistics. `search`
    (optional, e.g. the lenient water mask) is the larger area that may be labelled:
    pollution changes the water's appearance, so the polluted patch itself is often
    missing from the strict mask. Regions must still overlap the strict surface.
    `exclude` (e.g. debris blobs or glare) is removed from both masks. `shoreline`
    (row per column of `img`, from `reflection.mirror_axis`) is the mirror axis for the
    reflection test.
    """
    cfg = cfg or OilAlgaeConfig()
    H, W = img.shape[:2]
    scale = min(1.0, cfg.work_side / max(H, W))
    size = (max(1, int(W * scale)), max(1, int(H * scale)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    water_s = cv2.resize(water, size, interpolation=cv2.INTER_NEAREST)
    search_s = cv2.bitwise_or(water_s, cv2.resize(search, size, interpolation=cv2.INTER_NEAREST)) \
        if search is not None else water_s
    min_area = int(cfg.min_region_frac * size[0] * size[1])

    algae, exg = algae_mask(small, search_s if cfg.algae_use_search else water_s, cfg)
    if cfg.suppress_reflections and (shoreline is not None or cfg.mirror_fallback_to_mask):
        shore_s = shoreline * (size[1] / H) if shoreline is not None else None
        algae = suppress_mirror_reflections(small, algae, water_s, cfg, shore_s)
    algae = keep_on_surface(_clean(algae, min_area), water_s, cfg.min_surface_overlap)
    oil, maps = oil_mask(small, water_s, cfg, search_s if cfg.oil_use_search else None)
    oil[algae > 0] = 0
    oil = keep_on_surface(_clean(oil, min_area), water_s, cfg.min_surface_overlap)

    up = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    oil, algae = up(oil), up(algae)
    if exclude is not None:
        oil[exclude > 0] = 0
        algae[exclude > 0] = 0
    maps["exg"] = exg
    return {"oil": oil, "algae": algae, "maps": maps}
