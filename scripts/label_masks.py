"""Minimal OpenCV brush tool for labelling oil / algae masks.

    python scripts/label_masks.py --images data/oil_algae/real/images --masks data/oil_algae/real/masks

Controls
    left-drag  paint with the current class        right-drag  erase
    1 = oil (magenta)   2 = algae (green)   0 = eraser
    [ / ]  brush smaller / larger       f  flood-fill current class at last click
    s  save    n / p  next / previous image (auto-saves)    q / Esc  save and quit

Masks are saved as PNG with 0 = background, 1 = oil, 2 = algae.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images, read_image  # noqa: E402

COLORS = {1: (255, 0, 255), 2: (0, 200, 0)}
MAX_SIDE = 1100


class Labeler:
    def __init__(self, images: list[Path], mask_dir: Path):
        self.images, self.mask_dir = images, mask_dir
        self.idx, self.cls, self.brush = 0, 1, 12
        self.drawing, self.last = 0, (0, 0)
        self.load()

    def mask_path(self) -> Path:
        return self.mask_dir / (self.images[self.idx].stem + ".png")

    def load(self):
        img = read_image(self.images[self.idx])
        self.scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
        self.full_shape = img.shape[:2]
        self.img = cv2.resize(img, None, fx=self.scale, fy=self.scale) if self.scale < 1 else img
        mp = self.mask_path()
        if mp.exists():
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            self.mask = cv2.resize(m, (self.img.shape[1], self.img.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            self.mask = np.zeros(self.img.shape[:2], np.uint8)

    def save(self):
        full = cv2.resize(self.mask, (self.full_shape[1], self.full_shape[0]), interpolation=cv2.INTER_NEAREST)
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.mask_path()), full)
        print("saved", self.mask_path())

    def on_mouse(self, event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.drawing = 1 if event == cv2.EVENT_LBUTTONDOWN else 2
            self.last = (x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing = 0
        if self.drawing and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            value = self.cls if self.drawing == 1 else 0
            cv2.line(self.mask, self.last, (x, y), int(value), self.brush * 2)
            cv2.circle(self.mask, (x, y), self.brush, int(value), -1)
            self.last = (x, y)

    def render(self) -> np.ndarray:
        over = self.img.copy()
        for c, col in COLORS.items():
            over[self.mask == c] = col
        out = cv2.addWeighted(over, 0.45, self.img, 0.55, 0)
        name = {0: "eraser", 1: "oil", 2: "algae"}[self.cls]
        txt = f"[{self.idx + 1}/{len(self.images)}] {self.images[self.idx].name}  class={name}  brush={self.brush}"
        cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return out

    def run(self):
        cv2.namedWindow("label", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("label", self.on_mouse)
        while True:
            cv2.imshow("label", self.render())
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                self.save()
                break
            if k in (ord("0"), ord("1"), ord("2")):
                self.cls = k - ord("0")
            elif k == ord("["):
                self.brush = max(2, self.brush - 2)
            elif k == ord("]"):
                self.brush = min(80, self.brush + 2)
            elif k == ord("f"):
                ff = np.zeros((self.mask.shape[0] + 2, self.mask.shape[1] + 2), np.uint8)
                cv2.floodFill(self.mask, ff, self.last, int(self.cls))
            elif k == ord("s"):
                self.save()
            elif k in (ord("n"), ord("p")):
                self.save()
                self.idx = (self.idx + (1 if k == ord("n") else -1)) % len(self.images)
                self.load()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/oil_algae/real/images")
    ap.add_argument("--masks", default="data/oil_algae/real/masks")
    args = ap.parse_args()
    images = list_images(args.images)
    if not images:
        sys.exit(f"no images found in {args.images}")
    Labeler(images, Path(args.masks)).run()


if __name__ == "__main__":
    main()
