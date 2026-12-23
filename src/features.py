"""Hand-crafted features + SVM classifier for debris candidates.

Features per patch (resized to 64x64):
  * HSV colour histograms (16 H + 8 S + 8 V bins)
  * Lab mean / std (6)
  * HOG shape descriptor (324)
  * GLCM texture statistics at two distances (12)

The SVM separates true debris from false candidates (ripples, glints, reflections,
foam lines). Training samples are mined by running the candidate generator from
`classical_detector.py` over the training split and matching against ground truth.

CLI:
    python -m src.features --data data/debris --out models/svm_debris.joblib
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from .utils import MODELS_DIR, iou_matrix, label_path_for, list_images, load_yolo_labels, read_image

PATCH = 64
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def crop_patch(img: np.ndarray, box, pad: float = 0.15) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - pad * bw)); y1 = int(max(0, y1 - pad * bh))
    x2 = int(min(w, x2 + pad * bw)); y2 = int(min(h, y2 + pad * bh))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((PATCH, PATCH, 3), np.uint8)
    return cv2.resize(img[y1:y2, x1:x2], (PATCH, PATCH), interpolation=cv2.INTER_AREA)


def color_features(patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hists = [
        cv2.calcHist([hsv], [0], None, [16], [0, 180]),
        cv2.calcHist([hsv], [1], None, [8], [0, 256]),
        cv2.calcHist([hsv], [2], None, [8], [0, 256]),
    ]
    hist = np.concatenate([h.ravel() for h in hists])
    hist /= hist.sum() / 3 + 1e-9
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.concatenate([hist, lab.mean(0) / 255.0, lab.std(0) / 128.0])


def hog_features(gray: np.ndarray) -> np.ndarray:
    return hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)


def glcm_features(gray: np.ndarray) -> np.ndarray:
    q = (gray // 8).astype(np.uint8)  # 32 grey levels
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    feats = [graycoprops(glcm, p).mean(axis=1) for p in GLCM_PROPS]  # each (2,)
    out = np.concatenate(feats)
    out[0:2] /= 100.0  # contrast
    out[2:4] /= 10.0   # dissimilarity
    return out


def extract_features(patch: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return np.concatenate([color_features(patch), hog_features(gray), glcm_features(gray)]).astype(np.float32)


def extract_batch(img: np.ndarray, boxes) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, len(extract_features(np.zeros((PATCH, PATCH, 3), np.uint8)))), np.float32)
    return np.stack([extract_features(crop_patch(img, b)) for b in boxes])


# --------------------------------------------------------------------------- training


def _random_negatives(shape, water: np.ndarray, gt: np.ndarray, sizes: list[float], n: int, rng: random.Random):
    h, w = shape
    out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        s = rng.choice(sizes) if sizes else 32.0
        s = max(12.0, s * rng.uniform(0.7, 1.4))
        x1, y1 = rng.uniform(0, w - s), rng.uniform(0, h - s)
        box = np.array([[x1, y1, x1 + s, y1 + s]], np.float32)
        cx, cy = int(x1 + s / 2), int(y1 + s / 2)
        if water[min(cy, h - 1), min(cx, w - 1)] == 0:
            continue
        if len(gt) and iou_matrix(box, gt).max() > 0.05:
            continue
        out.append(box[0])
    return out


def mine_samples(data_dir: Path, split: str = "train", max_images: int = 500, seed: int = 0):
    """Run the candidate generator over a split and label candidates against ground truth."""
    from .classical_detector import ClassicalConfig, generate_candidates
    from .preprocess import preprocess
    from .water_mask import water_masks

    rng = random.Random(seed)
    images = list_images(data_dir / "images" / split)
    rng.shuffle(images)
    images = images[:max_images]
    X, y = [], []
    cfg = ClassicalConfig()
    for path in tqdm(images, desc=f"mining {split}"):
        raw = read_image(path)
        pre = preprocess(raw)
        img, scale = pre["image"], pre["scale"]
        h, w = img.shape[:2]
        gt = load_yolo_labels(label_path_for(path), raw.shape[1], raw.shape[0])[:, 1:] * scale
        _, water = water_masks(img)
        cands = generate_candidates(img, water, cfg)
        cand_boxes = np.array([c["box"] for c in cands], np.float32).reshape(-1, 4)

        pos, neg = [], []
        if len(cand_boxes):
            ious = iou_matrix(cand_boxes, gt) if len(gt) else np.zeros((len(cand_boxes), 0))
            best = ious.max(1) if ious.shape[1] else np.zeros(len(cand_boxes))
            for b, m in zip(cand_boxes, best):
                if m >= 0.3:
                    pos.append(b)
                elif m < 0.1:
                    neg.append(b)
        for g in gt:  # ground-truth boxes with jitter
            bw, bh = g[2] - g[0], g[3] - g[1]
            for _ in range(2):
                j = np.array([rng.uniform(-.1, .1) * bw, rng.uniform(-.1, .1) * bh,
                              rng.uniform(-.1, .1) * bw, rng.uniform(-.1, .1) * bh], np.float32)
                pos.append(g + j)
        sizes = [float(np.sqrt((g[2] - g[0]) * (g[3] - g[1]))) for g in gt]
        rng.shuffle(neg)
        neg = neg[: max(10, 3 * len(pos))]
        neg += _random_negatives((h, w), water, gt, sizes, n=max(3, len(gt)), rng=rng)

        if pos:
            X.append(extract_batch(img, pos)); y += [1] * len(pos)
        if neg:
            X.append(extract_batch(img, neg)); y += [0] * len(neg)
    return np.concatenate(X), np.array(y)


def train_svm(X: np.ndarray, y: np.ndarray, max_samples: int = 12000, seed: int = 0) -> CalibratedClassifierCV:
    """Grid-search an RBF SVM, then calibrate its decision values into probabilities (Platt scaling)."""
    if len(y) > max_samples:
        X, _, y, _ = train_test_split(X, y, train_size=max_samples, stratify=y, random_state=seed)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=seed)),
    ])
    grid = GridSearchCV(pipe, {"svm__C": [1, 10], "svm__gamma": ["scale", 0.001]},
                        cv=3, scoring="f1", n_jobs=-1, verbose=1)
    grid.fit(X, y)
    print("best params:", grid.best_params_, "cv f1: %.3f" % grid.best_score_)
    model = CalibratedClassifierCV(grid.best_estimator_, method="sigmoid", cv=3, ensemble=False)
    return model.fit(X, y)


def load_svm(path: str | Path | None = None):
    path = Path(path) if path else MODELS_DIR / "svm_debris.joblib"
    return joblib.load(path) if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description="Train the SVM debris classifier")
    ap.add_argument("--data", default="data/debris")
    ap.add_argument("--out", default=str(MODELS_DIR / "svm_debris.joblib"))
    ap.add_argument("--max-images", type=int, default=500)
    args = ap.parse_args()

    data_dir = Path(args.data)
    t0 = time.time()
    X, y = mine_samples(data_dir, "train", args.max_images)
    print(f"mined {len(y)} samples ({y.sum()} positive) in {time.time() - t0:.0f}s, dim={X.shape[1]}")
    model = train_svm(X, y)

    Xv, yv = mine_samples(data_dir, "val", max_images=150, seed=1)
    print(classification_report(yv, model.predict(Xv), target_names=["background", "debris"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
