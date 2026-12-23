"""Streamlit dashboard for water-surface pollution detection.

    streamlit run app.py
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.oil_algae import OilAlgaeConfig
from src.pipeline import PollutionPipeline, annotate
from src.preprocess import PreprocessConfig, preprocess
from src.utils import MODELS_DIR, PROJECT_ROOT, list_images
from src.yolo_detector import DEFAULT_WEIGHTS
from ui.ios_theme import apply_ios_theme, ios_card, section_header

# Title-page details shown in the header and footer; empty fields are hidden.
PROJECT = {
    "title": "Water Surface Pollution Detection Using Computer Vision",
    "subtitle": "A hybrid machine-vision system for floating debris, oil sheen and algae",
    "course": "Machine Vision",
    "author": "Aryan Singh Sisodia & Arnav Verma",
    "institution": "",
    "supervisor": "",
    "year": "2026",
}

REPORTS = PROJECT_ROOT / "reports"
SAMPLE_DIRS = {
    PROJECT_ROOT / "samples": "Sample",
    PROJECT_ROOT / "data/debris/images/test": "D_six test set",
    PROJECT_ROOT / "data/oil_algae/real/images": "Real photo (Wikimedia Commons)",
    PROJECT_ROOT / "data/oil_algae/synthetic/images": "Synthetic oil / algae",
}
MODE_LABELS = {"hybrid": "Hybrid (classical + YOLO11)", "yolo": "YOLO11n (deep learning)",
               "classical": "Classical machine vision"}
EVAL_LABELS = {"classical": "Classical (MSER + HOG/GLCM + SVM)", "yolo": "YOLO11n (fine-tuned)",
               "hybrid": "Hybrid fusion", "classical (no preprocessing)": "Classical, no preprocessing",
               "classical (no SVM)": "Classical, no SVM (threshold only)"}
CLASS_COLORS = {"Debris": "#FF9500", "Oil": "#D63AF9", "Algae": "#34C759"}

st.set_page_config(page_title="Water Surface Pollution Detection", layout="wide",
                   initial_sidebar_state="expanded")
apply_ios_theme(max_width=1180)

st.markdown("""
<style>
.hero {display: flex; gap: 20px; align-items: center; margin: 4px 0 24px;}
.hero .icon {width: 76px; height: 76px; min-width: 76px; border-radius: 18px; display: flex; align-items: center;
             justify-content: center; background: linear-gradient(160deg, #64D2FF 0%, #007AFF 55%, #0040DD 100%);
             box-shadow: 0 6px 16px rgba(0, 122, 255, 0.25);}
.hero .eyebrow {font-size: 13px; font-weight: 600; color: var(--ios-secondary); text-transform: uppercase;
                letter-spacing: 0.02em;}
.hero h1 {font-size: 34px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.12; margin: 2px 0 4px;
          padding: 0; color: var(--ios-label);}
.hero .subtitle {font-size: 17px; color: var(--ios-secondary); letter-spacing: -0.01em;}
.hero .chips {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px;}
.hero .chips span {background: var(--ios-card); color: var(--ios-label); font-size: 13px; padding: 4px 12px;
                   border-radius: 999px; box-shadow: var(--ios-shadow);}
.hero .chips span b {color: var(--ios-secondary); font-weight: 500;}
@media (max-width: 640px) {
  .hero {flex-direction: column; align-items: flex-start; gap: 12px;}
  .hero .icon {width: 60px; height: 60px; min-width: 60px; border-radius: 14px;}
  .hero h1 {font-size: 28px;}
}
.section {font-size: 22px; font-weight: 700; letter-spacing: -0.02em; color: var(--ios-label); margin: 28px 4px 10px;}
.kpi {background: var(--ios-card); border-radius: 16px; padding: 14px 16px; min-height: 128px;
      box-shadow: var(--ios-shadow);}
.kpi .label {font-size: 13px; font-weight: 500; color: var(--ios-secondary);}
.kpi .value {font-size: 28px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; margin-top: 4px;
             color: var(--ios-label);}
.kpi .note {font-size: 13px; color: var(--ios-secondary); margin-top: 4px; line-height: 1.35;}
.badge {display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 12px;
        letter-spacing: 0; vertical-align: middle; margin-left: 8px;}
.badge.Low {background: rgba(52, 199, 89, 0.16); color: var(--ios-green-text);}
.badge.Medium {background: rgba(255, 149, 0, 0.16); color: var(--ios-orange-text);}
.badge.High {background: rgba(255, 59, 48, 0.14); color: var(--ios-red-text);}
.figcap {font-size: 13px; color: var(--ios-secondary); text-align: center; line-height: 1.4; margin: 2px 0 0;}
.figcap b, .tabcap b {color: var(--ios-label); font-weight: 600;}
.tabcap {font-size: 13px; color: var(--ios-secondary); line-height: 1.4; margin: 0 4px 8px;}
.legend {display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--ios-label); margin: 10px 0 2px;
         justify-content: center;}
.legend span {display: inline-flex; align-items: center;}
.legend i {width: 12px; height: 12px; border-radius: 3px; display: inline-block; margin-right: 6px;}
.legend i.line {height: 3px; border-radius: 2px;}
.note-box {background: var(--ios-card); border-radius: 14px; padding: 14px 16px; font-size: 15px;
           color: var(--ios-label); box-shadow: var(--ios-shadow);}
[class*="st-key-ios-card"] .note-box {background: var(--ios-fill-2); box-shadow: none;}
.footer {margin-top: 40px; padding-top: 14px; border-top: 0.5px solid var(--ios-separator); font-size: 13px;
         color: var(--ios-secondary); text-align: center;}
.sidebar-title {font-size: 28px; font-weight: 700; letter-spacing: -0.02em; margin: 0 4px 2px;}
[data-testid="stSidebar"] .ios-section {margin-top: 18px;}
</style>
""", unsafe_allow_html=True)

DROP_ICON = ("<svg width='38' height='38' viewBox='0 0 24 24' fill='none' xmlns='http://www.w3.org/2000/svg'>"
             "<path d='M12 2.5C12 2.5 5 10.2 5 14.8C5 18.8 8.1 21.5 12 21.5C15.9 21.5 19 18.8 19 14.8C19 10.2 12 2.5 "
             "12 2.5Z' fill='white'/><path d='M8.6 15.2C8.6 17.1 10 18.6 12 18.6' stroke='#007AFF' stroke-width='1.6' "
             "stroke-linecap='round'/></svg>")


# --------------------------------------------------------------------------- helpers

class Figures:
    """Sequential figure / table numbering, like in a report."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Each tab is numbered like a separate report chapter."""
        self.fig = 0
        self.tab = 0

    def _caption(self, container, caption: str):
        self.fig += 1
        container.markdown(f"<div class='figcap'><b>Figure {self.fig}.</b> {caption}</div>", unsafe_allow_html=True)

    def image(self, container, img, caption: str, rgb: bool = True):
        if img.ndim == 3 and rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        container.image(img, width="stretch")
        self._caption(container, caption)

    def file(self, container, path: Path, caption: str):
        if not path.exists():
            container.info(f"{path.name} not found - run `python -m src.evaluate`.")
            return
        container.image(str(path), width="stretch")
        self._caption(container, caption)

    def chart(self, container, chart, caption: str):
        container.altair_chart(chart, width="stretch")
        self._caption(container, caption)

    def table(self, container, df: pd.DataFrame, caption: str, fmt: dict | None = None):
        """iOS-style list table; numeric columns are right-aligned."""
        self.tab += 1
        container.markdown(f"<div class='tabcap'><b>Table {self.tab}.</b> {caption}</div>", unsafe_allow_html=True)
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        sty = df.style.format(fmt or {}, na_rep="–").set_properties(subset=num, **{"text-align": "right"})
        sty = sty.set_table_styles([{"selector": f"th.col{df.columns.get_loc(c)}", "props": "text-align: right;"}
                                    for c in num])
        container.table(sty, hide_index=True, border="horizontal")


FIG = Figures()


def section(title: str, container=st):
    container.markdown(f"<div class='section'>{title}</div>", unsafe_allow_html=True)


def kpi(container, label: str, value: str, note: str = "", badge: str | None = None):
    b = f"<span class='badge {badge}'>{badge}</span>" if badge else ""
    container.markdown(f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}{b}</div>"
                       f"<div class='note'>{note}</div></div>", unsafe_allow_html=True)


def legend(show_water: bool, container=st):
    items = [("#FF8C00", "YOLO11", ""), ("#0080FF", "Classical", ""), ("#E02424", "Both agree", ""),
             ("#FF00FF", "Oil", ""), ("#00C800", "Algae", "")]
    if show_water:
        items += [("#00FFFF", "Water boundary", "line"), ("#FFFF00", "Shoreline", "line")]
    html = "".join(f"<span><i class='{c}' style='background:{col}'></i>{name}</span>" for col, name, c in items)
    container.markdown(f"<div class='legend'>{html}</div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models...")
def get_pipeline(mode: str, conf: float, oil_algae: bool, glare: bool, clahe: bool, denoise: bool, max_side: int,
                 mirror: bool, shoreline: bool):
    pre = PreprocessConfig(max_side=max_side, remove_glare=glare, clahe=clahe, denoise=denoise)
    return PollutionPipeline(mode=mode, conf=conf, oil_algae=oil_algae, pre_cfg=pre,
                             oil_cfg=OilAlgaeConfig(suppress_reflections=mirror), use_shoreline=shoreline)


@st.cache_data
def load_metrics() -> dict:
    f = REPORTS / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def decode_upload(file) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)


def sample_label(p: Path) -> str:
    for d, name in SAMPLE_DIRS.items():
        if p.parent == d:
            return f"{name}  -  {p.stem.replace('_', ' ')}"
    return p.name


def composition_chart(s: dict) -> alt.Chart:
    df = pd.DataFrame({"Class": ["Debris", "Oil", "Algae"],
                       "Share of water surface (%)": [s["debris_pct"], s["oil_pct"], s["algae_pct"]]})
    return alt.Chart(df).mark_bar(cornerRadiusEnd=6, height=22).encode(
        x=alt.X("Share of water surface (%):Q", scale=alt.Scale(domainMin=0)),
        y=alt.Y("Class:N", sort=None, title=None),
        color=alt.Color("Class:N", scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values())),
                        legend=None),
        tooltip=["Class", alt.Tooltip("Share of water surface (%):Q", format=".2f")],
    ).properties(height=150, background="transparent")


def timing_chart(timings: dict) -> alt.Chart:
    names = {"preprocess": "Preprocessing", "water_mask": "Water + shoreline", "classical": "Classical detector",
             "yolo": "YOLO11", "oil_algae": "Oil / algae"}
    df = pd.DataFrame({"Stage": [names.get(k, k) for k in timings if k != "total"],
                       "Time (ms)": [v * 1000 for k, v in timings.items() if k != "total"]})
    return alt.Chart(df).mark_bar(color="#007AFF", cornerRadiusEnd=5, height=14).encode(
        x="Time (ms):Q", y=alt.Y("Stage:N", sort=None, title=None, axis=alt.Axis(labelLimit=150)),
        tooltip=["Stage", alt.Tooltip("Time (ms):Q", format=".0f")]).properties(height=170, background="transparent")


def video_chart(df: pd.DataFrame) -> alt.Chart:
    long = df.reset_index().melt("frame", ["Pollution Index (%)", "Debris in frame"], "Series", "Value")
    return alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("frame:Q", title="Frame"), y=alt.Y("Value:Q", title=None),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#007AFF", "#FF9500"]),
                        legend=alt.Legend(orient="bottom", title=None)),
    ).properties(height=300, background="transparent")


# --------------------------------------------------------------------------- sidebar

yolo_ok = DEFAULT_WEIGHTS.exists()
svm_ok = (MODELS_DIR / "svm_debris.joblib").exists()
with st.sidebar:
    st.markdown("<div class='sidebar-title'>Settings</div>", unsafe_allow_html=True)
    section_header("Debris detector")
    modes = ["hybrid", "yolo", "classical"] if yolo_ok else ["classical"]
    mode = st.radio("Debris detector", modes, format_func=MODE_LABELS.get, label_visibility="collapsed")
    if not yolo_ok:
        st.warning("YOLO weights not found (models/yolo_debris.pt): only the classical detector is available.")
    if not svm_ok:
        st.info("SVM not trained yet: the classical detector uses a contrast score.")
    thr_file = MODELS_DIR / "thresholds.json"
    best_thr = json.loads(thr_file.read_text()) if thr_file.exists() else {}
    default_conf = float(np.clip(round(best_thr.get(mode, 0.35) * 20) / 20, 0.05, 0.95))
    with ios_card("conf"):
        conf = st.slider("Confidence threshold", 0.05, 0.95, default_conf, 0.05, key=f"conf_{mode}",
                         help="Defaults to the best-F1 operating point measured on the test set.")

    section_header("Surface pollution")
    with ios_card("surface"):
        oil_algae = st.toggle("Oil and algae", True)
        shoreline = st.toggle("Mirror shoreline", True,
                              help="Finds the row about which calm water mirrors the bank and removes everything "
                                   "above it from the water mask. Used only when the symmetry is strong.")
        mirror = st.toggle("Reflection test", True, disabled=not oil_algae,
                           help="Ignores green pixels whose mirror image above the shoreline is also green "
                                "(reflections of trees).")

    section_header("Preprocessing")
    with ios_card("pre"):
        glare = st.toggle("Glare removal", True, help="Inpaints specular glints.")
        clahe = st.toggle("CLAHE contrast", True)
        denoise = st.toggle("Bilateral denoising", True)
        max_side = st.select_slider("Working resolution (max side, px)", [640, 800, 1024, 1280], 1024)

    section_header("Display")
    with ios_card("display"):
        show_water = st.toggle("Water boundary and shoreline", True)

pipe = get_pipeline(mode, conf, oil_algae, glare, clahe, denoise, max_side, mirror, shoreline)
metrics = load_metrics()

# --------------------------------------------------------------------------- header

chips = [("Course", PROJECT["course"]), ("Submitted by", PROJECT["author"]), ("Supervisor", PROJECT["supervisor"]),
         ("Institution", PROJECT["institution"]), ("Year", PROJECT["year"])]
st.markdown(f"""
<div class="hero">
  <div class="icon">{DROP_ICON}</div>
  <div>
    <div class="eyebrow">{PROJECT['course']} &middot; Course Project</div>
    <h1>{PROJECT['title']}</h1>
    <div class="subtitle">{PROJECT['subtitle']}</div>
    <div class="chips">{''.join(f'<span><b>{k}</b>&nbsp; {v}</span>' for k, v in chips if v)}</div>
  </div>
</div>
""", unsafe_allow_html=True)

TABS = ["Overview", "Image Analysis", "Video Analysis", "Evaluation Results", "Methodology"]
# ?tab=...&sample=<path relative to the project> open a tab / example directly (shareable demo links)
qp_tab = st.query_params.get("tab")
tab_over, tab_img, tab_vid, tab_eval, tab_method = st.tabs(TABS, default=qp_tab if qp_tab in TABS else None)

# --------------------------------------------------------------------------- overview

with tab_over:
    FIG.reset()
    section("Abstract")
    with ios_card():
        st.markdown(
            "Floating litter, oil films and algal blooms are the most visible forms of surface-water pollution. "
            "This project builds a vision system that finds all three in ordinary RGB images and video and "
            "summarises them as a **Pollution Index**: the polluted share of the visible water surface. "
            "Two debris detectors are developed and compared: a **classical machine-vision pipeline** "
            "(background subtraction, MSER, HOG/GLCM texture features and an SVM) and a fine-tuned "
            "**YOLO11n** network; a fusion of both is also evaluated. Oil and algae are segmented with "
            "colour and texture analysis (HSV, excess-green index, hue variance, Gabor and GLCM features), "
            "and a **mirror-symmetry shoreline detector** separates real water from reflected banks.")

    det = metrics.get("detection", [])
    by = {(r.get("dataset", ""), r["mode"]): r for r in det}
    test_ds = next((r["dataset"] for r in det if not r["dataset"].startswith("debris_tudgv")), "")
    cross_ds = next((r["dataset"] for r in det if r["dataset"].startswith("debris_tudgv")), "")
    sfp = {r["dataset"]: r for r in metrics.get("surface_false_positives", [])}
    section("Key results")
    c = st.columns(4)
    if (test_ds, "yolo") in by:
        kpi(c[0], "YOLO11n mAP@0.5", f"{by[(test_ds, 'yolo')]['mAP50']:.3f}",
            f"vs. {by[(test_ds, 'classical')]['mAP50']:.3f} classical (D_six test set)")
    if (cross_ds, "hybrid") in by:
        kpi(c[1], "Hybrid on unseen data", f"{by[(cross_ds, 'hybrid')]['mAP50']:.3f}",
            f"mAP@0.5 vs. {by[(cross_ds, 'yolo')]['mAP50']:.3f} for YOLO alone (TUD-GV)")
    base, ablt = sfp.get("debris test"), sfp.get("debris test (no mirror shoreline)")
    if base and ablt:
        kpi(c[2], "False algae on clean water", f"{base['mean_false_algae_pct']:.1f} %",
            f"down from {ablt['mean_false_algae_pct']:.1f} % without the mirror shoreline")
    if (test_ds, "yolo") in by:
        kpi(c[3], "Processing speed", f"{by[(test_ds, 'yolo')]['fps_detector']:.0f} FPS",
            f"YOLO11n detector; full pipeline {by[(test_ds, 'yolo')]['fps_pipeline']:.0f} FPS")

    section("Objectives")
    with ios_card():
        st.markdown(
            "1. Detect and localise floating debris in water images and video.\n"
            "2. Segment oil sheen / slicks and algae on the water surface.\n"
            "3. Quantify pollution as a Pollution Index with Low / Medium / High severity.\n"
            "4. Compare classical machine vision with deep learning quantitatively (mAP, precision / recall, "
            "IoU, speed) and test generalisation on an unseen dataset.")

    section("System architecture")
    with ios_card():
        st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#007AFF", penwidth=0.8,
        fillcolor="#E8F2FF", fontcolor="#1C1C1E"];
  edge [color="#8E8E93", arrowsize=0.7];
  in [label="Image / video frame", fillcolor="#FFFFFF"];
  pre [label="Preprocessing\\nglare inpainting, CLAHE,\\nbilateral filter"];
  water [label="Water segmentation\\nK-means (Lab + texture)"];
  shore [label="Shoreline\\nmirror symmetry (NCC + Viterbi)"];
  cls [label="Classical detector\\nMSER + threshold, HOG/GLCM, SVM"];
  yolo [label="YOLO11n detector\\n(+ ByteTrack for video)"];
  fuse [label="Fusion"];
  oa [label="Oil / algae segmentation\\nHSV, ExG, hue variance,\\nGabor, GLCM, reflection test"];
  pi [label="Pollution Index\\n+ severity", fillcolor="#007AFF", fontcolor="white"];
  in -> pre -> water -> shore;
  pre -> cls; in -> yolo; cls -> fuse; yolo -> fuse;
  shore -> oa; fuse -> pi; oa -> pi; shore -> pi;
}
""", width="stretch")

    section("Datasets")
    FIG.table(st, pd.DataFrame([
        {"Dataset": "D_six (Zenodo 15195085)", "Content": "Pond images from an unmanned surface vehicle, 6 litter classes",
         "Images": 422, "Annotations": "1,645 boxes", "Use": "Training / validation / test (296 / 63 / 63)"},
        {"Dataset": "TUD-GV (Zenodo 13730228)", "Content": "Floating litter in rivers and canals",
         "Images": 1501, "Annotations": "8,181 boxes", "Use": "Unseen-domain test (150 images)"},
        {"Dataset": "Synthetic oil / algae", "Content": "Water photos with composited sheen, slicks and algae",
         "Images": 60, "Annotations": "Pixel masks", "Use": "Segmentation IoU"},
        {"Dataset": "Wikimedia Commons", "Content": "Real oil-sheen and algal-bloom photographs",
         "Images": 25, "Annotations": "None", "Use": "Qualitative evaluation"},
    ]), "Datasets used in this project.", fmt={"Images": "{:,}"})

# --------------------------------------------------------------------------- image analysis

with tab_img:
    FIG.reset()
    section("Input")
    with ios_card("image-input"):
        left, right = st.columns(2)
        up = left.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        samples = [p for d in SAMPLE_DIRS if d.exists() for p in list_images(d)[:40]]
        qp_sample = PROJECT_ROOT / st.query_params.get("sample", "-")
        sample = right.selectbox("Or choose an example image", [None] + samples, disabled=up is not None,
                                 index=samples.index(qp_sample) + 1 if qp_sample in samples else 0,
                                 format_func=lambda p: "Select an example..." if p is None else sample_label(p))
    img = decode_upload(up) if up is not None else (cv2.imread(str(sample)) if sample else None)

    if img is None:
        st.markdown("<div class='note-box'>Upload an image or choose an example to run the analysis. "
                    "Settings such as the detector and the preprocessing steps are in the sidebar.</div>",
                    unsafe_allow_html=True)
    else:
        t0 = time.perf_counter()
        res = pipe.process(img)
        elapsed = time.perf_counter() - t0
        s = res.stats
        ann = annotate(img, res, show_water=show_water, banner=False)

        section("Results")
        c = st.columns(5)
        kpi(c[0], "Pollution Index", f"{s['index']:.1f} %", "polluted share of the water surface", s["severity"])
        kpi(c[1], "Floating debris", f"{s['debris_count']}", f"objects, {s['debris_pct']:.1f} % of the water")
        kpi(c[2], "Oil sheen / slick", f"{s['oil_pct']:.1f} %", "of the water surface")
        kpi(c[3], "Algae", f"{s['algae_pct']:.1f} %", "of the water surface")
        kpi(c[4], "Processing time", f"{elapsed * 1000:.0f} ms", f"{MODE_LABELS[mode].split(' (')[0]} detector")

        st.write("")
        c1, c2 = st.columns(2)
        with c1, ios_card("fig-input"):
            FIG.image(st, img, "Input image.")
        with c2, ios_card("fig-output"):
            FIG.image(st, ann, f"Detected pollution ({MODE_LABELS[mode]}, confidence threshold {conf:.2f}).")
        legend(show_water)

        c3, c4 = st.columns([2, 3])
        with c3, ios_card("fig-composition"):
            FIG.chart(st, composition_chart(s), f"Composition of the Pollution Index. Water covers "
                      f"{s['water_pct_of_frame']:.0f} % of the frame; severity Low < 5 % <= Medium < 15 % <= High.")
        with c4:
            if res.detections:
                df = pd.DataFrame([{"No.": i + 1, "Source": {"both": "Both agree", "yolo": "YOLO11",
                                                           "classical": "Classical"}.get(d.source, d.source),
                                    "Confidence": d.score, "x1": int(d.box[0]), "y1": int(d.box[1]),
                                    "x2": int(d.box[2]), "y2": int(d.box[3])} for i, d in enumerate(res.detections)])
                FIG.table(st, df, "Detected debris objects (pixel coordinates in the input image).",
                          fmt={"Confidence": "{:.2f}"})
            else:
                st.markdown("<div class='note-box'>No floating debris above the confidence threshold.</div>",
                            unsafe_allow_html=True)

        d1, d2, _ = st.columns([1.2, 1.2, 2.6])
        ok, buf = cv2.imencode(".png", annotate(img, res, show_water=show_water))
        d1.download_button("Download annotated image", buf.tobytes(), "annotated.png", "image/png",
                           type="primary", width="stretch")
        report = {"settings": {"detector": mode, "confidence": conf, "oil_algae": oil_algae},
                  "stats": s, "timings_ms": {k: round(v * 1000, 1) for k, v in res.timings.items()},
                  "detections": [{"box": [round(v, 1) for v in d.box], "score": round(d.score, 4), "source": d.source}
                                 for d in res.detections]}
        d2.download_button("Download results (JSON)", json.dumps(report, indent=2), "results.json",
                           "application/json", width="stretch")

        section("Intermediate machine-vision stages")
        pre = preprocess(img, pipe.pre_cfg)
        stages = [(pre["resized"], "Resized input."), (pre["glare_mask"], "Specular glare mask (inpainted)."),
                  (pre["image"], "Enhanced: CLAHE + bilateral filter."), (None, "Processing time per stage."),
                  (res.water, "Water surface mask."), (res.debris, "Debris mask."), (res.oil, "Oil mask."),
                  (res.algae, "Algae mask.")]
        for row in range(2):
            cols = st.columns(4)
            for j, (col, (im, cap)) in enumerate(zip(cols, stages[row * 4:(row + 1) * 4])):
                with col, ios_card(f"stage-{row}-{j}"):
                    if im is None:
                        FIG.chart(st, timing_chart(res.timings), cap)
                    else:
                        FIG.image(st, im, cap)

# --------------------------------------------------------------------------- video analysis

with tab_vid:
    section("Input")
    with ios_card("video-input"):
        vid = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"], key="video")
        vc = st.columns(3, vertical_alignment="bottom")
        every_n = vc[0].number_input("Process every N-th frame", 1, 30, 1,
                                     help="Skipping frames is faster, but unique-object counting needs small motion "
                                          "between processed frames: ByteTrack associates boxes by overlap.")
        max_frames = vc[1].number_input("Maximum frames to process", 10, 2000, 150)
        save_out = vc[2].toggle("Save annotated video", True)
        st.caption("Tip: `samples/demo_pan.mp4` in the project folder is a short demo clip.")
    run = st.button("Run analysis", type="primary", disabled=vid is None)
    if vid is not None and run:
        tmp_in = Path(tempfile.mkdtemp()) / vid.name
        tmp_in.write_bytes(vid.read())
        cap = cv2.VideoCapture(str(tmp_in))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        section("Results")
        kpi_ph = st.container()
        frame_col, chart_col = st.columns([3, 2])
        with frame_col, ios_card("video-frame"):
            frame_ph = st.empty()
        with chart_col, ios_card("video-chart"):
            chart_ph = st.empty()
        prog = st.progress(0.0, text="Processing...")
        rows, writer, out_path = [], None, tmp_in.with_name("annotated.mp4")
        t0 = time.perf_counter()
        for i, (idx, ann, res, unique) in enumerate(pipe.process_video(tmp_in, every_n=int(every_n),
                                                                       max_frames=int(max_frames))):
            if save_out and writer is None:
                h, w = ann.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps / every_n, (w, h))
                if not writer.isOpened():
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / every_n, (w, h))
            if writer is not None:
                writer.write(ann)
            rows.append({"frame": idx, "Pollution Index (%)": res.stats["index"],
                         "Debris in frame": res.stats["debris_count"], "Unique debris": unique,
                         "Oil (%)": res.stats["oil_pct"], "Algae (%)": res.stats["algae_pct"]})
            frame_ph.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), caption=f"Frame {idx}", width="stretch")
            denom = min(total / every_n, max_frames) if total else max_frames
            rate = (i + 1) / (time.perf_counter() - t0)
            prog.progress(min(1.0, (i + 1) / max(denom, 1)), text=f"Processing frame {idx} ({rate:.1f} frames/s)")
            if i % 5 == 0:
                chart_ph.altair_chart(video_chart(pd.DataFrame(rows).set_index("frame")), width="stretch")
        if writer is not None:
            writer.release()
        prog.empty()
        if rows:
            df = pd.DataFrame(rows).set_index("frame")
            chart_ph.altair_chart(video_chart(df), width="stretch")
            c = kpi_ph.columns(4)
            label = "Unique debris objects" if pipe.yolo is not None else "Max debris in one frame"
            kpi(c[0], label, f"{rows[-1]['Unique debris']}", "ByteTrack IDs" if pipe.yolo is not None else "")
            kpi(c[1], "Mean Pollution Index", f"{df['Pollution Index (%)'].mean():.2f} %")
            kpi(c[2], "Peak Pollution Index", f"{df['Pollution Index (%)'].max():.2f} %",
                f"at frame {int(df['Pollution Index (%)'].idxmax())}")
            kpi(c[3], "Frames processed", f"{len(rows)}", f"{len(rows) / (time.perf_counter() - t0):.1f} frames/s")
            b1, b2, _ = st.columns([1.2, 1.2, 2.6])
            b1.download_button("Download per-frame CSV", df.to_csv().encode(), "video_stats.csv", "text/csv",
                               width="stretch")
            if writer is not None and out_path.exists():
                b2.download_button("Download annotated video", out_path.read_bytes(), "annotated.mp4", "video/mp4",
                                   width="stretch")

# --------------------------------------------------------------------------- evaluation

with tab_eval:
    FIG.reset()
    if not metrics:
        st.info("No evaluation results yet - run `python -m src.evaluate`.")
    else:
        def det_table(rows):
            return pd.DataFrame([{
                "Method": EVAL_LABELS.get(r["mode"], r["mode"]), "mAP@0.5": r["mAP50"], "mAP@0.5:0.95": r["mAP50_95"],
                "Precision": r["best_precision"], "Recall": r["best_recall"], "F1": r["best_f1"],
                "TP": r["best_TP"], "FP": r["best_FP"], "FN": r["best_FN"],
                "Detector FPS": r["fps_detector"], "Pipeline FPS": r["fps_pipeline"]} for r in rows])

        det_fmt = {k: "{:.3f}" for k in ("mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1")}
        det_fmt.update({k: "{:.1f}" for k in ("Detector FPS", "Pipeline FPS")})

        section("1. Debris detection: classical vs. deep learning")
        rows = [r for r in metrics["detection"] if r["dataset"] == test_ds]
        FIG.table(st, det_table(rows), f"Debris detection on the D_six test set ({rows[0]['images']} images, "
                  f"{rows[0]['gt_boxes']} objects, IoU 0.5). Precision / recall / F1 at each method's best-F1 "
                  "threshold. The last two rows are ablations of the classical pipeline.", fmt=det_fmt)
        c1, c2 = st.columns([3, 2])
        with c1, ios_card("fig-pr"):
            FIG.file(st, REPORTS / "pr_curves.png", "Precision-recall curves on the D_six test set.")
        with c2, ios_card("fig-confusion"):
            FIG.file(st, REPORTS / "confusion_hybrid.png", "Detection confusion matrix of the hybrid method.")

        section("2. Generalisation to an unseen dataset")
        rows = [r for r in metrics["detection"] if r["dataset"] == cross_ds]
        if rows:
            FIG.table(st, det_table(rows), f"Debris detection on {rows[0]['images']} TUD-GV images, a dataset "
                      "never used for training (different camera, rivers instead of a pond).", fmt=det_fmt)
            c1, _ = st.columns([3, 2])
            with c1, ios_card("fig-pr-cross"):
                FIG.file(st, REPORTS / "pr_curves_cross_dataset.png",
                         "Precision-recall curves on the unseen TUD-GV images.")

        section("3. Oil and algae segmentation")
        seg_names = {"synthetic": "Full pipeline", "synthetic (no preprocessing)": "No preprocessing",
                     "synthetic (no mirror shoreline)": "No mirror shoreline",
                     "synthetic (shoreline cut only, no reflection test)": "Shoreline cut, no reflection test"}
        fp = {r["dataset"]: r for r in metrics.get("surface_false_positives", [])}
        fp_names = {"Full pipeline": "debris test", "No mirror shoreline": "debris test (no mirror shoreline)",
                    "Shoreline cut, no reflection test": "debris test (shoreline cut only, no reflection test)"}
        seg_rows = []
        for r in metrics.get("segmentation", []):
            name = seg_names.get(r["dataset"], r["dataset"])
            f = fp.get(fp_names.get(name, ""), {})
            seg_rows.append({"Configuration": name, "Oil IoU": r["oil_IoU"], "Algae IoU": r["algae_IoU"],
                             "mIoU": r["mIoU"], "False oil (%)": f.get("mean_false_oil_pct", np.nan),
                             "False algae (%)": f.get("mean_false_algae_pct", np.nan)})
        c1, c2 = st.columns([3, 2])
        with c1:
            FIG.table(st, pd.DataFrame(seg_rows), "Oil / algae IoU on 60 synthetic images with pixel-exact masks, "
                      "and false detections on the 63 clean D_six test images (percentage of the water surface; "
                      "not measured for the preprocessing ablation).",
                      fmt={"Oil IoU": "{:.3f}", "Algae IoU": "{:.3f}", "mIoU": "{:.3f}",
                           "False oil (%)": "{:.1f}", "False algae (%)": "{:.1f}"})
            st.markdown("<div class='note-box'>The mirror shoreline and the reflection test are complementary: "
                        "cutting the water mask at the shoreline lets it grow into bright, sky-reflecting water "
                        "(more algae found, but also more tree reflections inside the mask), and the reflection "
                        "test removes those.</div>", unsafe_allow_html=True)
        with c2, ios_card("fig-seg"):
            FIG.file(st, REPORTS / "seg_examples_synthetic.png",
                     "Synthetic examples: image, ground truth and prediction (magenta = oil, green = algae).")

        section("4. Qualitative results and failure cases")
        with ios_card("fig-real"):
            FIG.file(st, REPORTS / "real_oil_algae_gallery.png",
                     "Predictions on real oil-sheen and algal-bloom photographs.")
        with ios_card("fig-failures"):
            FIG.file(st, REPORTS / "failure_gallery.png",
                     "Hardest D_six test images for the hybrid detector: green = found, yellow = missed, "
                     "red = false alarm.")

        section("5. Findings")
        with ios_card("findings"):
            st.markdown(
                "1. **Deep learning wins in-domain by a wide margin.** The classical pipeline is limited by candidate "
                "generation: on rippled water, local contrast cannot separate small distant litter from wave crests "
                "and reflections.\n"
                "2. **Hand-crafted features are essential to the classical pipeline.** Thresholding alone produces "
                "thousands of false alarms; HOG + GLCM + colour features with an SVM remove ~99 % of them.\n"
                "3. **Preprocessing improves precision, not recall.** CLAHE and bilateral filtering raise classical "
                "precision, but CLAHE harms colour-based oil / algae segmentation, so that branch uses the "
                "glare-removed image only.\n"
                "4. **How to fuse matters.** Averaging boxes degraded YOLO's accuracy; keeping YOLO's box and ranking "
                "classical-only detections below YOLO's preserves in-domain accuracy and improves results on the "
                "unseen dataset.\n"
                "5. **Geometry separates algae from reflections where colour cannot.** The mirror-symmetry shoreline "
                "and reflection test reduce false algae on clean water by more than half and double the algae IoU.")

# --------------------------------------------------------------------------- methodology

with tab_method:
    section("1. Preprocessing")
    with ios_card("m-pre"):
        st.markdown("Images are resized to a working resolution. **Specular glints** (small, very bright, "
                    "unsaturated blobs) are removed by Telea inpainting; contrast is enhanced with **CLAHE** on the "
                    "L channel of CIE-Lab (colours preserved) and noise is reduced with a **bilateral filter**, which "
                    "smooths ripples while keeping object edges.")
    section("2. Water segmentation and shoreline")
    with ios_card("m-water"):
        st.markdown("Pixels are clustered with **K-means** on Lab colour and local texture; clusters dominating a "
                    "seed region at the bottom of the frame form the water mask (morphological closing, largest "
                    "connected component, hole filling). Calm water acts as a planar mirror, so the **shoreline** is "
                    "found as the row about which each column is symmetric, using the normalised cross-correlation")
        st.latex(r"\mathrm{NCC}(a, x) = \frac{\sum_{k=1}^{K} \tilde I(a-k, x)\,\tilde I(a+k, x)}"
                 r"{\sqrt{\sum_k \tilde I(a-k, x)^2 \,\sum_k \tilde I(a+k, x)^2}}")
        st.markdown("where $\\tilde I$ is the zero-mean intensity in each window. A smooth shoreline path across "
                    "columns is obtained with dynamic programming (Viterbi), maximising "
                    "$\\sum_x \\mathrm{NCC}(a_x, x) - \\lambda |a_x - a_{x-1}|$.")
    section("3. Classical debris detector")
    with ios_card("m-classical"):
        st.markdown("A large median filter estimates the local water background; the Lab colour distance to it "
                    "highlights objects. Candidates come from a robust threshold")
        st.latex(r"T = \operatorname{median}(d) + k \cdot 1.4826 \cdot \operatorname{MAD}(d)")
        st.markdown("combined with an adaptive threshold and **MSER** regions, filtered by area, solidity and aspect "
                    "ratio. Each candidate is described by colour histograms (HSV), Lab statistics, **HOG** and "
                    "**GLCM** texture features (374 values) and classified by an RBF **SVM** trained with "
                    "hard-negative mining and calibrated probabilities.")
    section("4. Deep-learning detector")
    with ios_card("m-yolo"):
        st.markdown("**YOLO11n** (Ultralytics), pre-trained on COCO, is fine-tuned on D_six at 1280 px for 60 "
                    "epochs. In video, **ByteTrack** assigns persistent IDs to count unique objects.")
    section("5. Oil and algae segmentation")
    with ios_card("m-oil"):
        st.markdown("Algae: HSV hue band (green) confirmed by the excess-green index")
        st.latex(r"\mathrm{ExG} = \frac{2G - R - B}{R + G + B}")
        st.markdown("Oil sheen: the rainbow interference pattern gives a high chroma-weighted circular variance of "
                    "the Lab hue angle $\\theta$ in a local window")
        st.latex(r"V = 1 - \frac{\left|\sum_i c_i\, e^{j\theta_i}\right|}{\sum_i c_i}")
        st.markdown("Dark slicks: darker than the surrounding water and unusually smooth (low **Gabor** energy, high "
                    "**GLCM** homogeneity), since oil damps capillary ripples. Green pixels whose mirror image above "
                    "the shoreline is also green are rejected as reflections.")
    section("6. Fusion and Pollution Index")
    with ios_card("m-fusion"):
        st.markdown("Where YOLO and the classical detector agree, YOLO's box is kept and its score slightly "
                    "increased; confident classical-only detections are kept with a low score. The Pollution Index is")
        st.latex(r"\mathrm{PI} = 100 \cdot \frac{|\,D \cup O \cup A\,|}{|W|}")
        st.markdown("with $D$, $O$, $A$ the debris, oil and algae pixels and $W$ the water surface. "
                    "Severity: **Low** below 5 %, **Medium** below 15 %, **High** otherwise.")
    section("References")
    with ios_card("m-refs"):
        st.markdown(
            "1. Jocher, G., Qiu, J. *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics\n"
            "2. Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.\n"
            "3. Dalal, N., Triggs, B. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.\n"
            "4. Haralick, R. M., Shanmugam, K., Dinstein, I. *Textural Features for Image Classification.* "
            "IEEE Trans. SMC, 1973.\n"
            "5. Matas, J. et al. *Robust Wide-Baseline Stereo from Maximally Stable Extremal Regions.* BMVC 2002.\n"
            "6. Zuiderveld, K. *Contrast Limited Adaptive Histogram Equalization.* Graphics Gems IV, 1994.\n"
            "7. Telea, A. *An Image Inpainting Technique Based on the Fast Marching Method.* J. Graphics Tools, 2004.\n"
            "8. Woebbecke, D. M. et al. *Color Indices for Weed Identification Under Various Soil, Residue, and "
            "Lighting Conditions.* Trans. ASAE, 1995.\n"
            "9. D_six floating-litter dataset, Zenodo, doi:10.5281/zenodo.15195085.\n"
            "10. TUD-GV floating-litter dataset, Zenodo, record 13730228.")

# --------------------------------------------------------------------------- footer

st.markdown(f"<div class='footer'>{PROJECT['title']} &middot; {PROJECT['course']} course project"
            f"{' &middot; ' + PROJECT['author'] if PROJECT['author'] else ''} &middot; {PROJECT['year']}</div>",
            unsafe_allow_html=True)
