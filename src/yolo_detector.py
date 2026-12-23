"""YOLO11 debris detector (Ultralytics): fine-tuning, inference and video tracking.

CLI:
    # fine-tune (use --device mps on Apple Silicon, 0 for a CUDA GPU, cpu otherwise)
    python -m src.yolo_detector train --data data/debris/data.yaml --epochs 50 --device mps
    # quick inference
    python -m src.yolo_detector predict --source some_image.jpg
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from .utils import MODELS_DIR, Detection, iou

DEFAULT_WEIGHTS = MODELS_DIR / "yolo_debris.pt"
TRACKER_CFG = MODELS_DIR / "bytetrack_debris.yaml"


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloDebrisDetector:
    def __init__(self, weights: str | Path | None = None, conf: float = 0.05, iou: float = 0.5,
                 imgsz: int = 1024, device: str | None = None):
        from ultralytics import YOLO

        weights = Path(weights) if weights else DEFAULT_WEIGHTS
        if not weights.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {weights}. Train them with "
                "`python -m src.yolo_detector train` or notebooks/02_train_yolo.ipynb.")
        self.weights = weights
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = device or best_device()
        self.names = self.model.names
        self._tracker = None

    def _to_dets(self, result) -> list[Detection]:
        dets = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        for b, s, c, tid in zip(xyxy, scores, classes, ids):
            dets.append(Detection(box=tuple(float(v) for v in b), score=float(s),
                                  label=str(self.names.get(c, "debris")), source="yolo",
                                  track_id=None if tid is None else int(tid)))
        return dets

    def detect(self, img: np.ndarray) -> list[Detection]:
        res = self.model.predict(img, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        return self._to_dets(res)

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Per-frame detections with ByteTrack IDs attached; call once per video frame in order.

        ByteTrack only reports *confirmed* tracks, which drops new or fast-moving objects
        (especially when frames are skipped). Detection and tracking therefore run on separate
        model instances: every detection is returned, and IDs are attached by IoU where the
        tracker has one. IDs are only needed for counting unique objects.
        """
        from ultralytics import YOLO

        dets = self.detect(frame)
        if self._tracker is None:
            self._tracker = YOLO(str(self.weights))
        res = self._tracker.track(frame, conf=max(self.conf, 0.1), iou=self.iou, imgsz=self.imgsz,
                                  device=self.device, persist=True, tracker=str(TRACKER_CFG), verbose=False)[0]
        tracked = [t for t in self._to_dets(res) if t.track_id is not None]
        taken = set()
        for d in sorted(dets, key=lambda d: -d.score):
            best, best_iou = None, 0.3
            for k, t in enumerate(tracked):
                o = iou(d.box, t.box)
                if k not in taken and o >= best_iou:
                    best, best_iou = k, o
            if best is not None:
                taken.add(best)
                d.track_id = tracked[best].track_id
        return dets

    def reset_tracker(self):
        self._tracker = None


def train(data_yaml: str, base: str = "yolo11n.pt", epochs: int = 50, imgsz: int = 1024, batch: int = 8,
          device: str | None = None, project: str = "runs/debris", name: str = "yolo11n",
          fraction: float = 1.0) -> Path:
    from ultralytics import YOLO

    model = YOLO(base)
    model.train(data=str(Path(data_yaml).resolve()), epochs=epochs, imgsz=imgsz, batch=batch,
                device=device or best_device(), project=str(Path(project).resolve()), name=name,
                exist_ok=True, patience=15, fraction=fraction, plots=True,
                # water-friendly augmentation: no vertical flip (sky/bank orientation matters)
                fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, mosaic=1.0)
    best = Path(model.trainer.best)
    DEFAULT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, DEFAULT_WEIGHTS)
    print(f"copied {best} -> {DEFAULT_WEIGHTS}")
    return DEFAULT_WEIGHTS


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/debris/data.yaml")
    t.add_argument("--base", default="yolo11n.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=1024)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--device", default=None)
    t.add_argument("--fraction", type=float, default=1.0)
    p = sub.add_parser("predict")
    p.add_argument("--source", required=True)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    if args.cmd == "train":
        train(args.data, args.base, args.epochs, args.imgsz, args.batch, args.device, fraction=args.fraction)
    else:
        from .utils import read_image
        det = YoloDebrisDetector(args.weights, conf=args.conf)
        for d in det.detect(read_image(args.source)):
            print(f"{d.label:>10s} {d.score:.2f} {tuple(round(v) for v in d.box)}")


if __name__ == "__main__":
    main()
