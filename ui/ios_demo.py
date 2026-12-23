"""Minimal demo of the iOS theme: cards, a segmented control and an action button.

    streamlit run ui/ios_demo.py
"""
import pandas as pd
import streamlit as st

from ios_theme import apply_ios_theme, ios_card, large_title, section_header

st.set_page_config(page_title="Water Check", layout="centered")
apply_ios_theme(mobile_frame=True)

large_title("Water Check", "Surface pollution at a glance", eyebrow="Today")

view = st.segmented_control("Period", ["Day", "Week", "Month"], default="Day", required=True,
                            label_visibility="collapsed", width="stretch")

c1, c2 = st.columns(2)
c1.metric("Pollution Index", "4.2 %", "-1.3 %", delta_color="inverse")
c2.metric("Debris objects", "3", "+1", delta_color="inverse")

section_header("Analysis")
with ios_card():
    source = st.selectbox("Image source", ["Camera", "Photo library", "Example image"])
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    oil = st.toggle("Oil and algae segmentation", True)
    note = st.text_input("Location", placeholder="e.g. North pond")

section_header("Detector")
with ios_card():
    detector = st.radio("Detector", ["Hybrid", "YOLO11n", "Classical"], label_visibility="collapsed")

if st.button("Run Analysis", type="primary", width="stretch"):
    st.toast(f"Analysing ({detector}, {view.lower()} view, threshold {conf:.2f})")
st.button("Share Report", width="stretch")

section_header("Recent")
tab_list, tab_chart = st.tabs(["List", "Chart"])
history = pd.DataFrame({"Day": ["Mon", "Tue", "Wed", "Thu", "Fri"], "Index (%)": [6.1, 5.4, 4.9, 5.5, 4.2]})
with tab_list:
    st.table(history.set_index("Day").style.format("{:.1f}"))
with tab_chart:
    with ios_card():
        st.bar_chart(history, x="Day", y="Index (%)", height=200)
st.caption("Pollution Index = polluted share of the visible water surface.")
