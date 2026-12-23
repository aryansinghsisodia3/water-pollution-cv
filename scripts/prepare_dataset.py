"""Normalise any YOLO-format debris dataset into data/debris/{images,labels}/{train,val,test}.

Handles the three common layouts:
  * Roboflow export:  <root>/train/images, <root>/valid/images, <root>/test/images
  * Ultralytics:      <root>/images/train, <root>/labels/train, ...
  * Flat:             <root>/images/*.jpg + <root>/labels/*.txt  (split randomly 70/15/15)

Examples
  # Mendeley "Floating Waste and Aquatic Vegetation" (keep only floating_waste)
  python scripts/prepare_dataset.py --src data/raw/turbid --keep floating_waste
  # TU Delft TUD-GV (flat images + labels)
  python scripts/prepare_dataset.py --src data/raw/tudgv
  # Any Roboflow Universe export, merge every class into one "debris" class
  python scripts/prepare_dataset.py --src data/raw/roboflow_export
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


def read_names(root: Path) -> list[str]:
    for y in list(root.rglob("data.yaml")) + list(root.rglob("*.yaml")):
        try:
            cfg = yaml.safe_load(y.read_text())
        except Exception:
            continue
        names = cfg.get("names") if isinstance(cfg, dict) else None
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        if isinstance(names, list):
            return names
    for c in root.rglob("classes.txt"):
        return [l.strip() for l in c.read_text().splitlines() if l.strip()]
    return ["debris"]


def find_label(img: Path, root: Path) -> Path | None:
    candidates = []
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        candidates.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
    candidates.append(img.with_suffix(".txt"))
    # flat layouts such as <root>/images + <root>/labels_txt
    candidates += [d / f"{img.stem}.txt" for d in sorted(root.iterdir()) if d.is_dir() and d.name.startswith("labels")]
    for p in candidates:
        if p.exists():
            return p
    return None


def detect_split(img: Path, root: Path) -> str | None:
    for part in img.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[part.lower()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/debris")
    ap.add_argument("--keep", nargs="*", default=None, help="class names to keep (default: all)")
    ap.add_argument("--multi-class", action="store_true", help="keep original classes instead of a single 'debris' class")
    ap.add_argument("--resplit", action="store_true", help="ignore the source splits and split randomly")
    ap.add_argument("--keep-unlabeled", action="store_true", help="keep images that have no label file")
    ap.add_argument("--max-side", type=int, default=0, help="downscale images whose longest side exceeds this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    names = read_names(src)
    ids_in_labels = set()
    for t in src.rglob("*.txt"):
        if t.name == "classes.txt":
            continue
        for line in t.read_text(errors="ignore").splitlines():
            p = line.split()
            if len(p) >= 5:
                ids_in_labels.add(int(float(p[0])))
    if ids_in_labels and max(ids_in_labels) >= len(names):
        names = names[:1] if names != ["debris"] else []
        names = names + [f"class_{i}" for i in range(len(names), max(ids_in_labels) + 1)]
    keep_ids = {i for i, n in enumerate(names) if args.keep is None or n in args.keep}
    if args.multi_class:
        kept = [names[i] for i in sorted(keep_ids)]
        remap = {old: new for new, old in enumerate(sorted(keep_ids))}
    else:
        kept = ["debris"]
        remap = {old: 0 for old in keep_ids}
    print("source classes:", names, "-> output classes:", kept)

    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS and "__MACOSX" not in p.parts)
    labels = {p: find_label(p, src) for p in images}
    if not args.keep_unlabeled:
        skipped = [p for p in images if labels[p] is None]
        images = [p for p in images if labels[p] is not None]
        if skipped:
            print(f"skipping {len(skipped)} unlabeled images")
    splits = {p: detect_split(p, src) for p in images}
    if args.resplit or any(s is None for s in splits.values()) or len({s for s in splits.values()}) < 2:
        rng = random.Random(args.seed)
        shuffled = images[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test, n_val = int(n * args.test), int(n * args.val)
        for i, p in enumerate(shuffled):
            splits[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    if not any(s == "test" for s in splits.values()):  # carve a test split out of val
        vals = [p for p, s in splits.items() if s == "val"]
        for p in vals[: len(vals) // 2]:
            splits[p] = "test"

    if out.exists():
        shutil.rmtree(out)
    counts = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}
    for img, split in splits.items():
        lbl = labels[img]
        rows = []
        if lbl is not None:
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) >= 5 and int(float(p[0])) in remap:
                    rows.append(" ".join([str(remap[int(float(p[0]))])] + p[1:5]))
        stem = img.stem.replace(" ", "_").replace("(", "").replace(")", "")
        if (out / "images" / split / f"{stem}{img.suffix.lower()}").exists():
            stem = f"{img.parent.name}_{stem}"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        dst = out / "images" / split / f"{stem}{img.suffix.lower()}"
        if args.max_side:
            im = cv2.imread(str(img))
            s = args.max_side / max(im.shape[:2])
            if s < 1:
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        else:
            shutil.copy(img, dst)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        counts[split][0] += 1
        counts[split][1] += len(rows)

    cfg = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
           "names": {i: n for i, n in enumerate(kept)}}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for s, (ni, nb) in counts.items():
        print(f"{s:>5}: {ni} images, {nb} boxes")
    print("wrote", out / "data.yaml")


if __name__ == "__main__":
    main()
