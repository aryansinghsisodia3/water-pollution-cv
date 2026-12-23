"""Create a synthetic oil/algae test set with pixel-exact masks.

Real oil/algae images need hand-labelled masks (scripts/label_masks.py). This script
gives an additional, automatically-labelled benchmark by compositing physically
motivated patches onto real water photos:

  * algae      - textured green scum (hue 35-75, high saturation), mostly opaque
  * oil sheen  - thin-film interference: a smooth random "thickness" field is mapped
                 to cycling hues, blended translucently over the water
  * oil slick  - the water is darkened and its ripple texture is smoothed away

Masks are PNGs with 0 = background, 1 = oil, 2 = algae.

    python scripts/make_synthetic_oil_algae.py --backgrounds data/debris/images/test --n 60
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images, read_image  # noqa: E402
from src.water_mask import water_mask  # noqa: E402


def smooth_noise(h: int, w: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    small = rng.random((max(2, int(h / scale)), max(2, int(w / scale)))).astype(np.float32)
    n = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), scale / 3)
    return (n - n.min()) / (n.max() - n.min() + 1e-9)


def blob(h: int, w: int, region: tuple[int, int, int, int], rng: np.random.Generator, fill: float) -> np.ndarray:
    """Irregular blob inside region = (x, y, bw, bh): thresholded noise times an ellipse."""
    x, y, bw, bh = region
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ell = 1 - (((xx - (x + bw / 2)) / (bw / 2)) ** 2 + ((yy - (y + bh / 2)) / (bh / 2)) ** 2)
    n = smooth_noise(h, w, max(bw, bh) / 3, rng)
    field = np.clip(ell, 0, 1) * 0.6 + n * 0.4
    return (field > np.quantile(field, 1 - fill)).astype(np.uint8)


def add_algae(img, m, rng):
    h, w = m.shape
    hsv = np.zeros((h, w, 3), np.float32)
    tex = smooth_noise(h, w, 6, rng)
    hsv[..., 0] = rng.uniform(38, 70) + (tex - 0.5) * 12
    hsv[..., 1] = rng.uniform(130, 220) * (0.8 + 0.2 * tex)
    hsv[..., 2] = rng.uniform(90, 170) * (0.75 + 0.35 * tex)
    color = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2) * rng.uniform(0.7, 0.95)
    return (img * (1 - alpha[..., None]) + color * alpha[..., None]).astype(np.uint8)


def add_sheen(img, m, rng):
    h, w = m.shape
    thick = smooth_noise(h, w, rng.uniform(25, 60), rng)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    rainbow = np.zeros_like(hsv)
    rainbow[..., 0] = (thick * rng.uniform(300, 600)) % 180
    rainbow[..., 1] = rng.uniform(90, 170)
    rainbow[..., 2] = np.clip(hsv[..., 2] * 1.1 + 25, 0, 255)
    color = cv2.cvtColor(rainbow.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3) * rng.uniform(0.45, 0.7)
    return (img * (1 - alpha[..., None]) + color * alpha[..., None]).astype(np.uint8)


def add_slick(img, m, rng):
    smooth = cv2.GaussianBlur(img, (0, 0), 4).astype(np.float32) * rng.uniform(0.4, 0.6)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)
    return (img * (1 - alpha[..., None]) + smooth * alpha[..., None]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backgrounds", default="data/debris/images/test")
    ap.add_argument("--out", default="data/oil_algae/synthetic")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    prng = random.Random(args.seed)
    bgs = list_images(args.backgrounds)
    if not bgs:
        sys.exit(f"no background images in {args.backgrounds}")
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    for i in range(args.n):
        img = read_image(prng.choice(bgs))
        s = args.max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        water = water_mask(img) > 0
        label = np.zeros((h, w), np.uint8)
        kinds = prng.sample(["algae", "sheen", "slick"], k=prng.choice([1, 1, 2]))
        for kind in kinds:
            bw, bh = int(w * prng.uniform(0.2, 0.45)), int(h * prng.uniform(0.15, 0.35))
            x, y = prng.randint(0, w - bw), prng.randint(int(h * 0.35), h - bh)
            m = blob(h, w, (x, y, bw, bh), rng, fill=prng.uniform(0.05, 0.12)) & water & (label == 0)
            if m.sum() < 200:
                continue
            img = {"algae": add_algae, "sheen": add_sheen, "slick": add_slick}[kind](img, m, rng)
            label[m > 0] = 2 if kind == "algae" else 1
        cv2.imwrite(str(out / "images" / f"syn_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "masks" / f"syn_{i:03d}.png"), label)
    print(f"wrote {args.n} synthetic images to {out}")


if __name__ == "__main__":
    main()
