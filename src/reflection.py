"""Shoreline detection from mirror symmetry.

A calm water surface acts as a horizontal planar mirror: the bank above the shoreline
reappears, flipped, below it. For every image column we score each candidate mirror row `a`
with the normalised cross-correlation (NCC) between the k rows above `a` (flipped) and the
k rows below it; NCC is invariant to the gain/offset change of a reflection (it is darker
and less contrasted than the original).

The shoreline is a smooth curve, so instead of taking the per-column maximum (noisy on
ripples) we find the best *path* through the (row x column) NCC map with dynamic
programming (Viterbi): maximise sum NCC - penalty * |row jump|, with jumps limited to a
few rows per column. Water texture is also roughly self-symmetric, which creates a second
NCC peak inside the water; a mild prior favours the highest axis (the real shoreline).
The mean NCC along the path tells whether the scene has a mirror at all (high on calm
ponds, low on top-down views or algae mats); below `min_confidence` the axis is ignored.

Used for: (1) the algae reflection test, (2) removing bank pixels above the shoreline from
the water surface mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MirrorConfig:
    work_w: int = 320
    lo: float = 0.15            # search the axis between these fractions of the height
    hi: float = 0.9
    win: float = 0.2            # correlation window (fraction of height) above/below the axis
    col_smooth: int = 15        # average NCC over neighbouring columns
    max_jump: int = 1           # rows per column (at work resolution)
    jump_penalty: float = 0.05
    min_confidence: float = 0.72  # mean NCC along the path needed to trust the axis
    height_prior: float = 0.5     # penalty per unit of (axis row / height): prefer the highest mirror axis


def _ncc_map(g: np.ndarray, cfg: MirrorConfig) -> tuple[np.ndarray, np.ndarray]:
    h, w = g.shape
    k = max(8, int(cfg.win * h))
    axes = np.arange(max(int(cfg.lo * h), k), min(int(cfg.hi * h), h - k))
    ncc = np.full((len(axes), w), -1.0, np.float32)
    for i, a in enumerate(axes):
        up = g[a - k:a][::-1]
        dn = g[a:a + k]
        up = up - up.mean(0)
        dn = dn - dn.mean(0)
        ncc[i] = (up * dn).sum(0) / (np.sqrt((up ** 2).sum(0) * (dn ** 2).sum(0)) + 1e-6)
    return axes, cv2.blur(ncc, (cfg.col_smooth, 1))


def _viterbi(score: np.ndarray, max_jump: int, penalty: float) -> np.ndarray:
    n, w = score.shape
    jumps = np.arange(-max_jump, max_jump + 1)
    acc = score[:, 0].copy()
    back = np.zeros((n, w), np.int32)
    idx = np.arange(n)
    for x in range(1, w):
        cand = np.full((len(jumps), n), -np.inf, np.float32)
        for j, d in enumerate(jumps):
            src = idx + d
            ok = (src >= 0) & (src < n)
            cand[j, ok] = acc[src[ok]] - penalty * abs(d)
        best = cand.argmax(0)
        back[:, x] = idx + jumps[best]
        acc = cand[best, idx] + score[:, x]
    path = np.zeros(w, np.int32)
    path[-1] = int(acc.argmax())
    for x in range(w - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path


def mirror_axis(img: np.ndarray, cfg: MirrorConfig | None = None) -> tuple[np.ndarray, float]:
    """Return (shoreline row for every image column, confidence = mean NCC along the path)."""
    cfg = cfg or MirrorConfig()
    h0, w0 = img.shape[:2]
    s = cfg.work_w / w0
    small = cv2.resize(img, (cfg.work_w, max(32, int(round(h0 * s)))), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    axes, ncc = _ncc_map(g, cfg)
    if len(axes) == 0:
        return np.full(w0, h0, np.float32), 0.0
    prior = cfg.height_prior * (axes / g.shape[0])[:, None]
    path = _viterbi(ncc - prior, cfg.max_jump, cfg.jump_penalty)
    conf = float(ncc[path, np.arange(ncc.shape[1])].mean())
    rows = axes[path].astype(np.float32) * (h0 / g.shape[0])
    rows = np.interp(np.arange(w0), np.linspace(0, w0 - 1, len(rows)), rows).astype(np.float32)
    return rows, conf


def below_shoreline(shape: tuple[int, int], rows: np.ndarray, margin: float = 0.01) -> np.ndarray:
    """Binary mask of pixels below the shoreline (minus a small margin for the far bank edge)."""
    h, w = shape
    r = cv2.resize(rows.reshape(1, -1), (w, 1), interpolation=cv2.INTER_LINEAR).ravel() if len(rows) != w else rows
    yy = np.arange(h)[:, None]
    return ((yy >= (r - margin * h)[None, :]) * 255).astype(np.uint8)
