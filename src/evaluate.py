"""Evaluation: classical vs YOLO vs hybrid debris detection, oil/algae segmentation IoU,
preprocessing ablation and a failure-case gallery.

    python -m src.evaluate --data data/debris --split test
    python -m src.evaluate --data data/debris --split test --modes classical --max-images 50

Outputs (in reports/):
    metrics.json, metrics.md        - all numbers
    pr_curves.png                   - precision/recall curves per mode
    confusion_<mode>.png            - class-agnostic detection confusion matrix
    failures/ + failure_gallery.png - worst images (most FP + FN) with GT vs prediction
    seg_examples.png                - oil/algae segmentation examples
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from .oil_algae import OilAlgaeConfig, segment_oil_algae  # noqa: E402
from .pipeline import PollutionPipeline  # noqa: E402
from .preprocess import PreprocessConfig, preprocess  # noqa: E402
from .utils import PROJECT_ROOT, iou_matrix, label_path_for, list_images, load_yolo_labels, read_image  # noqa: E402
from .pipeline import surface_masks  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"


# --------------------------------------------------------------------------- detection metrics


def match_image(pred_boxes: np.ndarray, pred_scores: np.ndarray, gt: np.ndarray, iou_thr: float):
    """Greedy score-ordered matching. Returns (is_tp per prediction sorted by score, scores sorted)."""
    order = np.argsort(-pred_scores)
    pred_boxes, pred_scores = pred_boxes[order], pred_scores[order]
    tp = np.zeros(len(pred_boxes), bool)
    if len(gt) and len(pred_boxes):
        ious = iou_matrix(pred_boxes, gt)
        taken = np.zeros(len(gt), bool)
        for i in range(len(pred_boxes)):
            cand = np.where(~taken)[0]
            if not len(cand):
                break
            j = cand[np.argmax(ious[i, cand])]
            if ious[i, j] >= iou_thr:
                tp[i], taken[j] = True, True
    return tp, pred_scores


def average_precision(records: list[tuple[np.ndarray, np.ndarray]], n_gt: int) -> dict:
    """records: per image (is_tp, scores). All-point interpolated AP (VOC 2010+/COCO style)."""
    if not records or n_gt == 0:
        return {"ap": 0.0, "precision": np.array([]), "recall": np.array([]), "scores": np.array([])}
    tp = np.concatenate([r[0] for r in records])
    scores = np.concatenate([r[1] for r in records])
    order = np.argsort(-scores)
    tp, scores = tp[order], scores[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "precision": precision, "recall": recall, "scores": scores}


def evaluate_mode(pipe: PollutionPipeline, images: list[Path], conf: float, iou_thr: float = 0.5,
                  label: str = "") -> dict:
    recs50, recs_coco = [], {t: [] for t in np.arange(0.5, 0.96, 0.05).round(2)}
    n_gt, per_image, times, det_times = 0, [], [], []
    for path in tqdm(images, desc=f"eval {label or pipe.mode}"):
        img = read_image(path)
        gt = load_yolo_labels(label_path_for(path), img.shape[1], img.shape[0])[:, 1:]
        t0 = time.perf_counter()
        res = pipe.process(img)
        times.append(time.perf_counter() - t0)
        det_times.append(sum(v for k, v in res.timings.items() if k in ("classical", "yolo")))
        boxes = np.array([d.box for d in res.all_detections], np.float32).reshape(-1, 4)
        scores = np.array([d.score for d in res.all_detections], np.float32)
        n_gt += len(gt)
        tp, s = match_image(boxes, scores, gt, iou_thr)
        recs50.append((tp, s))
        for t in recs_coco:
            recs_coco[t].append(match_image(boxes, scores, gt, t))
        per_image.append({"path": str(path), "n_gt": len(gt), "tp_flags": tp, "scores": s,
                          "boxes_sorted": boxes[np.argsort(-scores)], "gt": gt.tolist()})

    ap50 = average_precision(recs50, n_gt)
    ap_range = [average_precision(r, n_gt)["ap"] for r in recs_coco.values()]
    # best-F1 operating point from the PR curve
    best_conf = conf
    if len(ap50["precision"]):
        f1 = 2 * ap50["precision"] * ap50["recall"] / np.maximum(ap50["precision"] + ap50["recall"], 1e-9)
        best_conf = float(ap50["scores"][int(np.argmax(f1))])
    out = {"mode": label or pipe.mode, "images": len(images), "gt_boxes": n_gt,
           "mAP50": round(ap50["ap"], 4), "mAP50_95": round(float(np.mean(ap_range)), 4),
           "fps_pipeline": round(len(times) / max(sum(times), 1e-9), 2),
           "fps_detector": round(len(det_times) / max(sum(det_times), 1e-9), 2)}
    for tag, thr in (("", conf), ("best_", best_conf)):
        TP = FP = FN = 0
        for p in per_image:
            keep = p["scores"] >= thr
            n_tp = int(p["tp_flags"][keep].sum())
            TP += n_tp; FP += int(keep.sum()) - n_tp; FN += p["n_gt"] - n_tp
            if tag == "best_":
                p.update(tp=n_tp, fp=int(keep.sum()) - n_tp, fn=p["n_gt"] - n_tp,
                         pred_boxes=p["boxes_sorted"][keep].tolist())
        prec, rec = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
        out.update({f"{tag}conf": round(thr, 3), f"{tag}precision": round(prec, 4), f"{tag}recall": round(rec, 4),
                    f"{tag}f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                    f"{tag}TP": TP, f"{tag}FP": FP, f"{tag}FN": FN})
    out.update({"_curve": ap50, "_per_image": per_image})
    return out


# --------------------------------------------------------------------------- plots


def plot_pr(results: list[dict], out: Path):
    plt.figure(figsize=(6, 5))
    for r in results:
        c = r["_curve"]
        if len(c["recall"]):
            plt.plot(c["recall"], c["precision"], label=f"{r['mode']} (AP50={r['mAP50']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.xlim(0, 1); plt.ylim(0, 1.02)
    plt.title("Debris detection: precision-recall @ IoU 0.5"); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


def plot_confusion(r: dict, out: Path):
    cm = np.array([[r["best_TP"], r["best_FN"]], [r["best_FP"], 0]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v) if (i, j) != (1, 1) else "-", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["debris", "background"]); ax.set_yticks([0, 1], ["debris", "background"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title(f"{r['mode']} @ best-F1 conf {r['best_conf']:.2f}")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def failure_gallery(r: dict, out_dir: Path, k: int = 12, iou_thr: float = 0.5):
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = sorted(r["_per_image"], key=lambda p: p["fp"] + p["fn"], reverse=True)[:k]
    tiles = []
    for p in worst:
        img = read_image(p["path"])
        gt, pred = np.array(p["gt"]).reshape(-1, 4), np.array(p["pred_boxes"]).reshape(-1, 4)
        ious = iou_matrix(pred, gt)
        th = max(2, img.shape[1] // 500)
        for j, g in enumerate(gt):
            hit = ious.shape[0] > 0 and ious[:, j].max() >= iou_thr
            cv2.rectangle(img, tuple(map(int, g[:2])), tuple(map(int, g[2:])), (0, 255, 0) if hit else (0, 255, 255), th)
        for i, b in enumerate(pred):
            ok = ious.shape[1] > 0 and ious[i].max() >= iou_thr
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (255, 128, 0) if ok else (0, 0, 255), th)
        name = Path(p["path"]).stem
        cv2.imwrite(str(out_dir / f"{name}.jpg"), img)
        if max(img.shape[:2]) > 1280:
            s = 1280 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        tiles.append((cv2.cvtColor(img, cv2.COLOR_BGR2RGB), f"{name}\nFP={p['fp']} FN={p['fn']}"))
    if not tiles:
        return
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (im, title) in zip(np.atleast_1d(axes).ravel(), tiles):
        ax.imshow(im); ax.set_title(title, fontsize=8)
    fig.suptitle(f"Failure cases ({r['mode']}): green=GT found, yellow=GT missed, blue=TP, red=FP", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir.parent / "failure_gallery.png", dpi=110); plt.close(fig)


def qualitative_gallery(images: list[Path], out: Path, cols: int = 5):
    """Annotated predictions (classical branch + oil/algae) for images without ground truth."""
    from .pipeline import annotate
    pipe = PollutionPipeline("classical", conf=0.9, oil_algae=True)
    tiles = []
    for p in tqdm(images, desc="qualitative"):
        img = read_image(p)
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        res = pipe.process(img)
        s = res.stats
        title = f"{p.stem}: PI {s['index']:.0f}% (oil {s['oil_pct']:.0f}%, algae {s['algae_pct']:.0f}%)"
        tiles.append((cv2.cvtColor(annotate(img, res, banner=False), cv2.COLOR_BGR2RGB), title))
    if not tiles:
        return
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.8 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (im, title) in zip(np.atleast_1d(axes).ravel(), tiles):
        ax.imshow(im); ax.set_title(title, fontsize=8)
    fig.suptitle("Predictions on real photographs: magenta = oil, green = algae, cyan = water boundary")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- segmentation


def evaluate_segmentation(root: Path, pre_cfg: PreprocessConfig, label: str, examples_out: Path | None = None,
                          oil_cfg: OilAlgaeConfig | None = None, use_shoreline: bool = True) -> dict | None:
    images = list_images(root / "images")
    pairs = [(p, root / "masks" / f"{p.stem}.png") for p in images]
    pairs = [(p, m) for p, m in pairs if m.exists()]
    if not pairs:
        return None
    inter = {1: 0, 2: 0}; union = {1: 0, 2: 0}; tp_fp = {1: 0, 2: 0}; tp_fn = {1: 0, 2: 0}
    per_img_iou = {1: [], 2: []}
    examples = []
    for p, mpath in tqdm(pairs, desc=f"seg {label}"):
        raw = read_image(p)
        gt = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        pre = preprocess(raw, pre_cfg)
        work = pre["deglared"]
        gt = cv2.resize(gt, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
        masks = surface_masks(pre, use_shoreline=use_shoreline)
        seg = segment_oil_algae(work, masks["surface"], oil_cfg, exclude=pre["glare_mask"], search=masks["search"],
                                shoreline=masks["shoreline"])
        for cls, key in ((1, "oil"), (2, "algae")):
            pr, g = seg[key] > 0, gt == cls
            i, u = int((pr & g).sum()), int((pr | g).sum())
            inter[cls] += i; union[cls] += u; tp_fp[cls] += int(pr.sum()); tp_fn[cls] += int(g.sum())
            if g.any():
                per_img_iou[cls].append(i / max(u, 1))
        if examples_out is not None and len(examples) < 6:
            examples.append((work, gt, seg))
    out = {"dataset": label, "images": len(pairs)}
    for cls, key in ((1, "oil"), (2, "algae")):
        out[f"{key}_IoU"] = round(inter[cls] / max(union[cls], 1), 4)
        out[f"{key}_precision"] = round(inter[cls] / max(tp_fp[cls], 1), 4)
        out[f"{key}_recall"] = round(inter[cls] / max(tp_fn[cls], 1), 4)
        out[f"{key}_mean_image_IoU"] = round(float(np.mean(per_img_iou[cls])), 4) if per_img_iou[cls] else None
    out["mIoU"] = round((out["oil_IoU"] + out["algae_IoU"]) / 2, 4)
    if examples_out is not None and examples:
        fig, axes = plt.subplots(len(examples), 3, figsize=(10, 2.8 * len(examples)))
        axes = np.atleast_2d(axes)
        for row, (img, gt, seg) in zip(axes, examples):
            pred = np.zeros_like(gt); pred[seg["oil"] > 0] = 1; pred[seg["algae"] > 0] = 2
            cmap = matplotlib.colors.ListedColormap(["black", "magenta", "limegreen"])
            row[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); row[0].set_title("image")
            row[1].imshow(gt, cmap=cmap, vmin=0, vmax=2); row[1].set_title("ground truth")
            row[2].imshow(pred, cmap=cmap, vmin=0, vmax=2); row[2].set_title("prediction")
            for a in row:
                a.axis("off")
        fig.suptitle(f"Oil (magenta) / algae (green) segmentation - {label}")
        fig.tight_layout(); fig.savefig(examples_out, dpi=110); plt.close(fig)
    return out


# --------------------------------------------------------------------------- report


def write_markdown(metrics: dict, out: Path):
    lines = ["# Evaluation results", ""]
    det = metrics.get("detection", [])
    if det:
        groups = {}
        for r in det:
            groups.setdefault(r.get("dataset", "test"), []).append(r)
        for ds, rows in groups.items():
            lines += [f"## Debris detection - {ds} (class-agnostic, IoU 0.5)", "",
                      "| Mode | mAP@0.5 | mAP@0.5:0.95 | best-F1 conf | Precision | Recall | F1 | TP | FP | FN | Detector FPS | Pipeline FPS |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                lines.append(f"| {r['mode']} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['best_conf']:.2f} | {r['best_precision']:.3f} | "
                             f"{r['best_recall']:.3f} | {r['best_f1']:.3f} | {r['best_TP']} | {r['best_FP']} | {r['best_FN']} | "
                             f"{r['fps_detector']:.1f} | {r['fps_pipeline']:.1f} |")
            lines += ["", "Precision / recall / F1 are reported at each mode's best-F1 confidence threshold "
                      f"(at a fixed threshold of {rows[0]['conf']}: " +
                      ", ".join(f"{r['mode']} F1={r['f1']:.3f}" for r in rows) + ").", ""]
    seg = metrics.get("segmentation", [])
    if seg:
        lines += ["## Oil / algae segmentation", "",
                  "| Dataset | Images | Oil IoU | Oil P | Oil R | Algae IoU | Algae P | Algae R | mIoU |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in seg:
            lines.append(f"| {s['dataset']} | {s['images']} | {s['oil_IoU']:.3f} | {s['oil_precision']:.3f} | {s['oil_recall']:.3f} | "
                         f"{s['algae_IoU']:.3f} | {s['algae_precision']:.3f} | {s['algae_recall']:.3f} | {s['mIoU']:.3f} |")
        lines.append("")
    sfp = metrics.get("surface_false_positives", [])
    if sfp:
        lines += ["## False oil / algae on clean water", "",
                  "Debris test images contain no oil or algae, so every flagged pixel is a false positive.", "",
                  "| Dataset | Images | Mean false oil % | Mean false algae % | Images with > 5 % false algae |",
                  "|---|---|---|---|---|"]
        for s in sfp:
            lines.append(f"| {s['dataset']} | {s['images']} | {s['mean_false_oil_pct']:.2f} | "
                         f"{s['mean_false_algae_pct']:.2f} | {s['images_with_false_algae_gt_5pct']} |")
        lines.append("")
    out.write_text("\n".join(lines))


def surface_false_positives(images: list[Path], label: str, oil_cfg: OilAlgaeConfig | None = None,
                            use_shoreline: bool = True) -> dict:
    """Oil/algae coverage reported on images that contain neither (every pixel is a false positive)."""
    pipe = PollutionPipeline("classical", conf=1.01, oil_algae=True, oil_cfg=oil_cfg, use_shoreline=use_shoreline)
    oil, algae = [], []
    for p in tqdm(images, desc=f"surface FP {label}"):
        s = pipe.process(read_image(p)).stats
        oil.append(s["oil_pct"]); algae.append(s["algae_pct"])
    return {"dataset": label, "images": len(images),
            "mean_false_oil_pct": round(float(np.mean(oil)), 2), "mean_false_algae_pct": round(float(np.mean(algae)), 2),
            "images_with_false_algae_gt_5pct": int(np.sum(np.array(algae) > 5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/debris")
    ap.add_argument("--split", default="test")
    ap.add_argument("--modes", nargs="+", default=["classical", "yolo", "hybrid"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--cross-data", default="data/debris_tudgv", help="unseen dataset for a generalisation test")
    ap.add_argument("--cross-max", type=int, default=150)
    ap.add_argument("--seg-dirs", nargs="*", default=["data/oil_algae/synthetic", "data/oil_algae/real"])
    args = ap.parse_args()

    REPORTS.mkdir(exist_ok=True)
    images = list_images(Path(args.data) / "images" / args.split)[: args.max_images]
    metrics: dict = {"detection": [], "segmentation": [], "surface_false_positives": []}
    results = []
    test_name = f"{Path(args.data).name} {args.split}"

    if images:
        pipes = {}
        for mode in args.modes:
            try:
                pipes[mode] = PollutionPipeline(mode=mode, conf=args.conf, oil_algae=False)
            except FileNotFoundError as e:
                print(f"skipping {mode}: {e}")
                continue
            results.append(evaluate_mode(pipes[mode], images, args.conf, label=mode))
        if not args.no_ablation and "classical" in pipes:
            no_pre = replace(PreprocessConfig(), remove_glare=False, clahe=False, denoise=False)
            results.append(evaluate_mode(PollutionPipeline("classical", args.conf, False, pre_cfg=no_pre),
                                         images, args.conf, label="classical (no preprocessing)"))
            p = PollutionPipeline("classical", args.conf, False)
            p.classical.svm = None
            results.append(evaluate_mode(p, images, args.conf, label="classical (no SVM)"))
        for r in results:
            r["dataset"] = test_name
        plot_pr(results, REPORTS / "pr_curves.png")
        for r in results:
            if r["mode"] in args.modes:
                plot_confusion(r, REPORTS / f"confusion_{r['mode']}.png")
        main_mode = next((r for r in results if r["mode"] == "hybrid"), results[0] if results else None)
        if main_mode:
            failure_gallery(main_mode, REPORTS / "failures")
        thresholds = {r["mode"]: r["best_conf"] for r in results if r["mode"] in args.modes}
        (PROJECT_ROOT / "models" / "thresholds.json").write_text(json.dumps(thresholds, indent=2))

        cross = list_images(Path(args.cross_data) / "images" / "test") if args.cross_data else []
        if cross:
            rng = np.random.default_rng(0)
            cross = [cross[i] for i in sorted(rng.choice(len(cross), min(args.cross_max, len(cross)), replace=False))]
            cross_results = [evaluate_mode(pipes[m], cross, args.conf, label=m) for m in pipes]
            for r in cross_results:
                r["dataset"] = f"{Path(args.cross_data).name} (unseen, {len(cross)} imgs)"
            plot_pr(cross_results, REPORTS / "pr_curves_cross_dataset.png")
            results += cross_results
        metrics["detection"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
        metrics["surface_false_positives"].append(surface_false_positives(images, test_name))
        if not args.no_ablation:
            metrics["surface_false_positives"].append(surface_false_positives(
                images, f"{test_name} (no mirror shoreline)", use_shoreline=False))
            metrics["surface_false_positives"].append(surface_false_positives(
                images, f"{test_name} (shoreline cut only, no reflection test)",
                OilAlgaeConfig(suppress_reflections=False)))

    for d in args.seg_dirs:
        root = Path(d)
        if not root.exists():
            continue
        name = root.name
        s = evaluate_segmentation(root, PreprocessConfig(), name, REPORTS / f"seg_examples_{name}.png")
        if s:
            metrics["segmentation"].append(s)
            if not args.no_ablation:
                no_pre = replace(PreprocessConfig(), remove_glare=False, clahe=False, denoise=False)
                metrics["segmentation"].append(evaluate_segmentation(root, no_pre, f"{name} (no preprocessing)"))
                metrics["segmentation"].append(evaluate_segmentation(
                    root, PreprocessConfig(), f"{name} (no mirror shoreline)", use_shoreline=False))
                metrics["segmentation"].append(evaluate_segmentation(
                    root, PreprocessConfig(), f"{name} (shoreline cut only, no reflection test)",
                    oil_cfg=OilAlgaeConfig(suppress_reflections=False)))

    real = Path("data/oil_algae/real/images")
    if real.exists():
        qualitative_gallery(list_images(real), REPORTS / "real_oil_algae_gallery.png")

    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_markdown(metrics, REPORTS / "metrics.md")
    print((REPORTS / "metrics.md").read_text())


if __name__ == "__main__":
    main()
