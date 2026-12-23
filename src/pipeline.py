"""End-to-end pipeline: preprocess -> water mask -> detectors -> fusion -> Pollution Index.

Modes
    classical : OpenCV candidates + SVM, plus oil/algae colour-texture segmentation
    yolo      : YOLO11 debris detector, plus oil/algae colour-texture segmentation
    hybrid    : both debris branches fused (see `pollution_index.fuse_detections`)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .classical_detector import ClassicalConfig, ClassicalDebrisDetector
from .oil_algae import OilAlgaeConfig, segment_oil_algae
from .pollution_index import FusionConfig, debris_mask, fuse_detections, pollution_index
from .preprocess import PreprocessConfig, preprocess
from .reflection import MirrorConfig, below_shoreline, mirror_axis
from .utils import Detection
from .water_mask import WaterMaskConfig, water_masks

MODES = ("classical", "yolo", "hybrid")
COLORS = {"yolo": (0, 165, 255), "classical": (255, 128, 0), "both": (0, 0, 255)}
SEVERITY_COLORS = {"Low": (60, 180, 60), "Medium": (0, 190, 255), "High": (40, 40, 230)}


@dataclass
class PipelineResult:
    detections: list[Detection]          # boxes in ORIGINAL image coordinates, score >= conf
    all_detections: list[Detection]      # every scored box (for mAP computation)
    water: np.ndarray                    # masks at ORIGINAL resolution
    debris: np.ndarray
    oil: np.ndarray
    algae: np.ndarray
    stats: dict
    timings: dict = field(default_factory=dict)
    shoreline: np.ndarray | None = None  # mirror-symmetry shoreline, row per ORIGINAL column


def surface_masks(pre: dict, water_cfg: WaterMaskConfig | None = None, use_shoreline: bool = True) -> dict:
    """Water masks for each branch.

    debris_search : lenient mask from the contrast-enhanced image (what the debris detector sees)
    surface       : strict mask from the colour-faithful image - denominator of the Pollution Index
    search        : lenient mask from the colour-faithful image - region searched for oil sheen
    shoreline     : mirror-symmetry shoreline (row per column) if the scene has a reliable
                    reflection, else None. Then surface = search = lenient mask below the
                    shoreline: this removes banks whose colour matches their own reflection.
    """
    surface, search = water_masks(pre["deglared"], water_cfg)
    debris_search = search if pre["deglared"] is pre["image"] else water_masks(pre["image"], water_cfg)[1]
    shoreline, conf = None, 0.0
    if use_shoreline:
        rows, conf = mirror_axis(pre["deglared"])
        if conf >= MirrorConfig().min_confidence:
            shoreline = rows
            below = below_shoreline(surface.shape, rows)
            # an axis that would delete most of the water is more likely wrong than the mask
            if (surface & below).sum() >= 0.5 * surface.sum():
                # the strict mask only exists to keep banks out; the shoreline now does that, so the
                # lenient mask (which also covers bright sky-reflecting water) becomes the surface
                surface = search = search & below
    return {"surface": surface, "search": search, "debris_search": debris_search,
            "shoreline": shoreline, "mirror_confidence": conf}


def _scale_det(d: Detection, s: float) -> Detection:
    return Detection(box=tuple(v / s for v in d.box), score=d.score, label=d.label, source=d.source,
                     track_id=d.track_id, extra=d.extra)


class PollutionPipeline:
    def __init__(self, mode: str = "hybrid", conf: float = 0.35, oil_algae: bool = True,
                 yolo_weights=None, svm_path=None, yolo_imgsz: int = 1280, pre_cfg: PreprocessConfig | None = None,
                 classical_cfg: ClassicalConfig | None = None, oil_cfg: OilAlgaeConfig | None = None,
                 water_cfg: WaterMaskConfig | None = None, fusion_cfg: FusionConfig | None = None,
                 use_shoreline: bool = True):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.conf, self.do_oil_algae = mode, conf, oil_algae
        self.use_shoreline = use_shoreline
        self.pre_cfg = pre_cfg or PreprocessConfig()
        self.oil_cfg, self.water_cfg, self.fusion_cfg = oil_cfg, water_cfg, fusion_cfg
        self.classical = ClassicalDebrisDetector(classical_cfg, svm_path) if mode in ("classical", "hybrid") else None
        self.yolo = None
        if mode in ("yolo", "hybrid"):
            from .yolo_detector import YoloDebrisDetector
            self.yolo = YoloDebrisDetector(yolo_weights, imgsz=yolo_imgsz)

    def process(self, img: np.ndarray, track: bool = False) -> PipelineResult:
        t = {}
        t0 = time.perf_counter()
        pre = preprocess(img, self.pre_cfg)
        work, raw_small, scale = pre["image"], pre["resized"], pre["scale"]
        t["preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        masks = surface_masks(pre, self.water_cfg, self.use_shoreline)
        surface, search, debris_search = masks["surface"], masks["search"], masks["debris_search"]
        t["water_mask"] = time.perf_counter() - t0

        classical_dets: list[Detection] = []
        yolo_dets: list[Detection] = []
        if self.classical is not None:
            t0 = time.perf_counter()
            classical_dets = self.classical.detect(work, debris_search)
            t["classical"] = time.perf_counter() - t0
        if self.yolo is not None:
            t0 = time.perf_counter()
            # YOLO sees the un-enhanced full-resolution frame (its training distribution);
            # boxes are mapped into the working resolution for fusion
            yolo_dets = self.yolo.track(img) if track else self.yolo.detect(img)
            yolo_dets = [_scale_det(d, 1.0 / scale) for d in yolo_dets]
            t["yolo"] = time.perf_counter() - t0

        if self.mode == "classical":
            all_dets = classical_dets
        elif self.mode == "yolo":
            all_dets = yolo_dets
        else:
            all_dets = fuse_detections(yolo_dets, classical_dets, self.fusion_cfg)
        # classical-only boxes must lie on the water surface; YOLO has learned its own context
        h, w = debris_search.shape
        on_water = lambda d: debris_search[min(h - 1, max(0, int((d.box[1] + d.box[3]) / 2))),
                                           min(w - 1, max(0, int((d.box[0] + d.box[2]) / 2)))] > 0
        all_dets = [d for d in all_dets if d.source != "classical" or on_water(d)]
        dets = [d for d in all_dets if d.score >= self.conf]

        deb = debris_mask(surface.shape, dets)
        oil = algae = np.zeros_like(surface)
        if self.do_oil_algae:
            t0 = time.perf_counter()
            seg = segment_oil_algae(pre["deglared"], surface, self.oil_cfg,
                                    exclude=cv2.bitwise_or(deb, pre["glare_mask"]), search=search,
                                    shoreline=masks["shoreline"])
            oil, algae = seg["oil"], seg["algae"]
            t["oil_algae"] = time.perf_counter() - t0
        # pollution sits on the water by definition, even where the strict surface mask missed it
        water = surface | deb | oil | algae

        stats = pollution_index(water, deb, oil, algae)
        stats["debris_count"] = len(dets)
        stats["mirror_confidence"] = round(float(masks["mirror_confidence"]), 3)
        t["total"] = sum(t.values())

        H, W = img.shape[:2]
        up = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) if scale != 1.0 else m
        return PipelineResult(
            detections=[_scale_det(d, scale) for d in dets],
            all_detections=[_scale_det(d, scale) for d in all_dets],
            water=up(water), debris=up(deb), oil=up(oil), algae=up(algae), stats=stats, timings=t,
            shoreline=None if masks["shoreline"] is None else
            np.interp(np.arange(W) * scale, np.arange(len(masks["shoreline"])), masks["shoreline"]) / scale)

    # ------------------------------------------------------------------ video

    def process_video(self, path: str | Path, every_n: int = 1, max_frames: int | None = None
                      ) -> Iterator[tuple[int, np.ndarray, PipelineResult, int]]:
        """Yield (frame_idx, annotated_frame, result, unique_debris_count).

        With a YOLO branch, ByteTrack IDs give a count of unique objects across frames;
        the classical-only mode reports the maximum per-frame count instead.
        """
        cap = cv2.VideoCapture(str(path))
        use_track = self.yolo is not None
        if use_track:
            self.yolo.reset_tracker()
        seen_ids: set[int] = set()
        max_count, idx, done = 0, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and done >= max_frames):
                break
            if idx % every_n == 0:
                res = self.process(frame, track=use_track)
                seen_ids.update(d.track_id for d in res.detections if d.track_id is not None)
                max_count = max(max_count, len(res.detections))
                unique = len(seen_ids) if use_track else max_count
                yield idx, annotate(frame, res), res, unique
                done += 1
            idx += 1
        cap.release()


def annotate(img: np.ndarray, res: PipelineResult, show_water: bool = True, banner: bool = True) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    overlay[res.oil > 0] = (255, 0, 255)
    overlay[res.algae > 0] = (0, 200, 0)
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    thick = max(2, int(max(img.shape[:2]) / 600))
    if show_water:
        contours, _ = cv2.findContours(res.water, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 0), thick)
        if res.shoreline is not None:
            pts = np.stack([np.arange(len(res.shoreline)), res.shoreline], 1).astype(np.int32)
            cv2.polylines(out, [np.ascontiguousarray(pts[::4])], False, (0, 255, 255), thick)
    font_scale = max(0.4, max(img.shape[:2]) / 2400)
    for d in res.detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = COLORS.get(d.source, (0, 0, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        tag = f"{d.score:.2f}" + (f" #{d.track_id}" if d.track_id is not None else "")
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 3 if y1 - th - base - 4 >= 0 else y2 + th + 3
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 6, ty + base - 1), color, cv2.FILLED)
        cv2.putText(out, tag, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    if not banner:
        return out
    s = res.stats
    banner = f"PI {s['index']:.1f}%  {s['severity']}  | debris {s['debris_count']}  oil {s['oil_pct']:.1f}%  algae {s['algae_pct']:.1f}%"
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, thick)
    cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), cv2.FILLED)
    cv2.putText(out, banner, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1,
                SEVERITY_COLORS.get(s["severity"], (255, 255, 255)), thick)
    return out
