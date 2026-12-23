# Water Surface Pollution Detection (Hybrid Machine Vision)

Detects **floating debris**, **oil sheen / slicks** and **algae** on water surfaces from images or
video, and reports a **Pollution Index** (polluted share of the water surface) with a severity level.
A classical machine-vision pipeline (OpenCV + hand-crafted features + SVM) is combined with a
fine-tuned **YOLO11n** detector, and the two are compared quantitatively.

```
Input -> Preprocess (glare inpainting, CLAHE, bilateral) -> Water masks (K-means, strict + lenient)
      -> Shoreline from mirror symmetry (NCC + Viterbi) -> cut banks off the water mask
      -> Classical debris: background-difference map -> threshold + MSER -> HOG/GLCM/colour -> SVM
      -> YOLO11n debris detector
      -> Oil (chroma hue-variance sheen, dark+smooth slick) / Algae (HSV + excess-green)
      -> Fusion -> Pollution Index (Low / Medium / High) -> Streamlit dashboard
```

## Setup

```bash
cd water-pollution-cv
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

| Folder | Content | Source |
|---|---|---|
| `data/debris/` | 422 USV images of a pond, 1,645 boxes (6 litter classes merged into `debris`), split 296/63/63 | [D_six, Zenodo 15195086](https://doi.org/10.5281/zenodo.15195085) (CC-BY 4.0) |
| `data/debris_tudgv/` | 1,501 images, 8,181 boxes - **unseen** dataset for the generalisation test | [TUD-GV, Zenodo 13730228](https://zenodo.org/records/13730228) |
| `data/oil_algae/synthetic/` | 60 water photos with composited sheen / slick / algae and pixel-exact masks | `scripts/make_synthetic_oil_algae.py` |
| `data/oil_algae/real/images/` | 25 real oil-sheen and algae photos (credits in `credits.csv`) | Wikimedia Commons |

Re-create everything from scratch:

```bash
# debris (download the zips from the Zenodo links above into data/raw/<name>/ and unzip)
python scripts/prepare_dataset.py --src data/raw/dsix --out data/debris --resplit --max-side 1920
python scripts/prepare_dataset.py --src data/raw/tudgv --out data/debris_tudgv --resplit --val 0 --test 1.0 --max-side 1920
# any Roboflow / FloW export in YOLO format works the same way
# oil / algae
python scripts/fetch_oil_algae_images.py
python scripts/make_synthetic_oil_algae.py --backgrounds data/debris/images/test --n 60
python scripts/label_masks.py      # paint masks for the real photos: 1 = oil, 2 = algae, s = save, n = next
```

## Train

```bash
python -m src.features --data data/debris                     # SVM (mines candidates, ~8 min on CPU)
python -m src.yolo_detector train --epochs 60 --imgsz 1280 --device mps   # or notebooks/02_train_yolo.ipynb on Colab
```

## Evaluate

```bash
python -m src.evaluate          # writes reports/metrics.md, PR curves, confusion matrices, failure gallery
```

## Demo app

```bash
streamlit run app.py
```

A public copy can be hosted on [Streamlit Community Cloud](https://share.streamlit.io): connect this
GitHub repository, set the entry file to `app.py`, and choose Python 3.12. The free host sleeps after
12 hours without visitors; the first visit afterwards takes a minute to wake it up.

Upload an image or a video (or pick a sample), switch between **classical / YOLO / hybrid**, toggle
preprocessing steps, inspect every intermediate mask, and download annotated output and per-frame CSVs.
`scripts/make_demo_video.py` creates a short panning video for the video tab.

The UI follows Apple's Human Interface Guidelines and the system light / dark appearance
(`ui/ios_theme.py` + `.streamlit/config.toml`); `streamlit run ui/ios_demo.py` shows the theme on its own.

## Project layout

```
src/preprocess.py          glare mask + inpainting, CLAHE (Lab L), bilateral filter
src/water_mask.py          K-means (Lab + texture) water segmentation, strict and lenient operating points
src/reflection.py          shoreline from mirror symmetry (column-wise NCC + Viterbi path)
src/classical_detector.py  background-difference map, robust/adaptive threshold, MSER, contour filtering, SVM scoring
src/features.py            colour histograms, HOG, GLCM features; SVM training (hard-negative mining)
src/oil_algae.py           algae (HSV, ExG), oil sheen (chroma hue variance), dark slick (Gabor energy, GLCM homogeneity)
src/yolo_detector.py       YOLO11 fine-tuning, inference and ByteTrack video tracking
src/pollution_index.py     detection fusion, Pollution Index, severity
src/pipeline.py            end-to-end pipeline + annotation, image and video
src/evaluate.py            mAP, P/R/F1, FPS, IoU, ablations, cross-dataset test, failure gallery
app.py                     Streamlit dashboard
ui/ios_theme.py            reusable iOS-style theme: apply_ios_theme(), ios_card(), large_title(), section_header()
ui/ios_demo.py             minimal demo of the theme (cards, segmented control, action buttons)
notebooks/01_eda.ipynb     dataset statistics and step-by-step visualisation of the pipeline
notebooks/02_train_yolo.ipynb  Colab GPU training
```

## Results

See [`reports/metrics.md`](reports/metrics.md) (generated) and the figures in `reports/`.

### Debris detection (D_six test set, 63 images, 232 objects, IoU 0.5)

| Mode | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Pipeline FPS* |
|---|---|---|---|---|---|---|
| Classical (MSER/threshold + HOG/GLCM + SVM) | 0.185 | 0.046 | 0.537 | 0.220 | 0.312 | 2.5 |
| YOLO11n (fine-tuned) | **0.895** | **0.591** | 0.915 | 0.836 | **0.874** | **10.2** |
| Hybrid (fusion) | 0.892 | 0.587 | **0.923** | 0.828 | 0.873 | 2.4 |
| Classical, no preprocessing | 0.183 | 0.051 | 0.424 | 0.228 | 0.297 | 2.8 |
| Classical, no SVM (threshold only) | 0.003 | 0.001 | 0.009 | 0.172 | 0.016 | 6.2 |

P / R / F1 at each mode's best-F1 threshold (saved to `models/thresholds.json` and used by the app).
*Apple M-series laptop, includes preprocessing, water masks and oil/algae segmentation; the YOLO
network alone runs at ~40 FPS.

### Generalisation to an unseen dataset (TUD-GV, 150 images, never used for training)

| Mode | mAP@0.5 | mAP@0.5:0.95 | Recall | F1 |
|---|---|---|---|---|
| Classical | 0.089 | 0.036 | 0.166 | 0.190 |
| YOLO11n | 0.292 | 0.133 | 0.378 | 0.407 |
| Hybrid | **0.309** | **0.138** | **0.394** | **0.412** |

![PR curves](reports/pr_curves.png)

### Oil / algae segmentation

Oil / algae IoU on the 60-image synthetic set (pixel-exact masks), and false alarms on the 63 clean
D_six test images (no oil or algae, so every flagged pixel is wrong; % of the water area):

| Configuration | Oil IoU | Algae IoU | mIoU | False oil | False algae |
|---|---|---|---|---|---|
| Full pipeline (mirror shoreline + reflection test) | 0.235 | **0.118** | **0.177** | 3.6 % | **6.8 %** |
| shoreline cut only, no reflection test | 0.235 | 0.077 | 0.156 | 3.6 % | 17.5 % |
| no mirror shoreline (colour + K-means only) | 0.234 | 0.062 | 0.148 | 3.8 % | 15.1 % |

The two geometric steps are complementary: cutting the mask at the shoreline lets the surface grow
into bright, sky-reflecting water (more true algae found, but also more tree reflections inside the
mask), and the reflection test then removes those. On the 11 real algae photos the pipeline flags on
average 37 % of the water as algae.

Qualitative results on real photos: `reports/real_oil_algae_gallery.png`; failure cases:
`reports/failure_gallery.png`; full tables: `reports/metrics.md`.

### Findings

1. **Learned features win in-domain by a wide margin** (mAP@0.5 0.90 vs 0.19). The classical
   pipeline's bottleneck is candidate generation: on a rippled pond, local contrast cannot separate
   small far-away litter from wave crests and reflections (candidate recall@0.5 is only ~0.40).
2. **The SVM is essential to the classical pipeline**: thresholding alone produces ~4,600 false
   positives on 63 images; HOG + GLCM + colour features reduce them by two orders of magnitude.
3. **Preprocessing helps precision, not recall**: CLAHE + bilateral filtering raises classical precision
   (0.42 -> 0.54) but leaves recall unchanged. For oil/algae, CLAHE *hurts* (it equalises lightness
   locally and flattens the darkness/chroma cues), so that branch uses the glare-removed image only.
4. **How to fuse matters**: averaging YOLO and classical boxes and boosting agreement strongly
   *lowered* validation mAP@0.5 from 0.92 to 0.77, because classical boxes localise poorly. Keeping
   YOLO's box and ranking classical-only detections below YOLO's gives the same in-domain accuracy and
   **better generalisation** (+1.7 mAP points, +1.6 recall points on the unseen dataset): the
   training-free classical branch finds objects whose appearance YOLO never saw.
5. **Colour rules cannot tell algae from tree reflections, but geometry can.** Calm water is a planar
   mirror, so the shoreline is the row about which the scene is vertically symmetric. It is found by
   normalised cross-correlation of each column with its flipped self plus a Viterbi (dynamic
   programming) path across columns, and is only used when the symmetry is strong (~70 % of D_six
   frames, ~5 % of non-mirror scenes). Cutting the water mask at the shoreline and discarding green
   pixels whose mirror partner is also green reduces false algae on clean water **from 15 % to 6.8 %**
   and doubles synthetic algae IoU (0.06 -> 0.12). Without a confident shoreline the reflection test
   is skipped: guessing the axis from the water mask erased real blooms under trees.

## Known limitations

- **Reflections vs algae**: reflections of trees and green banks have the same colour statistics as algae
  (measured on our data: saturation median 103 vs 105, excess-green 0.20 vs 0.21), so pixel-colour rules
  cannot separate them. The mirror shoreline + reflection test (both toggles in the app) remove most of
  these, but also hide real blooms right below green trees, and need a visible, calm shoreline: on
  rippled water, top-down views or when the bank is occluded the symmetry is too weak and the
  pipeline falls back to colour + K-means only. A learned segmentation model (U-Net / DeepLabV3+) is
  the natural next step.
- **Domain shift**: all detectors lose most of their accuracy on the unseen TUD-GV dataset
  (different camera height, river scenes, smaller objects); fine-tuning on a few labelled images from
  the target site is the most effective fix.
- **Dark slicks on calm water**: oil dampens ripples, but a calm pond is already smooth, so the
  smoothness cue is weak; shadows and dark reflections can be confused with slicks.
- **Water mask trade-off**: a strict mask excludes banks but also misses the far, reflective water
  band where most litter collects; the pipeline therefore uses a lenient mask to search for debris and a
  strict mask to measure the surface (or the lenient mask below the shoreline when a mirror is found).
- **Video tracking**: ByteTrack associates boxes by overlap, so unique-object counts are only reliable
  when every frame (or nearly every frame) is processed; with large camera motion between processed
  frames small objects get new IDs or none.
- **Real oil/algae masks** must be painted by hand with `scripts/label_masks.py`; until then the
  segmentation numbers come from the synthetic set only.
