"""Build a short demo video by panning a camera window across water images.

Useful for trying the video tab (ByteTrack unique-object counting) without your own footage.

    python scripts/make_demo_video.py --images data/debris/images/test --out samples/demo_pan.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/debris/images/test")
    ap.add_argument("--out", default="samples/demo_pan.mp4")
    ap.add_argument("--n-images", type=int, default=3)
    ap.add_argument("--frames-per-image", type=int, default=60)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    images = list_images(args.images)[: args.n_images]
    if not images:
        sys.exit(f"no images in {args.images}")
    W, H = args.size
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for p in images:
        img = cv2.imread(str(p))
        s = max(W * 1.4 / img.shape[1], H * 1.15 / img.shape[0])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]
        for t in np.linspace(0, 1, args.frames_per_image):
            x = int(t * (iw - W))
            y = int((ih - H) * (0.5 + 0.5 * np.sin(t * np.pi) * 0.8))
            writer.write(img[y:y + H, x:x + W])
    writer.release()
    print(f"wrote {args.out} ({len(images) * args.frames_per_image} frames)")


if __name__ == "__main__":
    main()
