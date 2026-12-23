"""iOS (Human Interface Guidelines) look for Streamlit apps.

Usage, at the top of a page script (after ``st.set_page_config``)::

    from ui.ios_theme import apply_ios_theme, ios_card, large_title, section_header

    apply_ios_theme()                      # responsive, max 1180 px wide
    apply_ios_theme(mobile_frame=True)     # 480 px "phone" column, also on desktop

Pair it with the ``[theme.light]`` / ``[theme.dark]`` palette in ``.streamlit/config.toml`` so that the
parts Streamlit draws itself (dataframes, charts, menus) follow the same colours and the system
light / dark setting.
"""
from __future__ import annotations

import html

import streamlit as st

FONT_STACK = ('-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", '
              'Helvetica, Arial, sans-serif')

LIGHT = {
    "bg": "#F2F2F7", "card": "#FFFFFF", "fill": "#E5E5EA", "fill-2": "#F2F2F7",
    "label": "#000000", "secondary": "#8E8E93", "tertiary": "#C7C7CC",
    "separator": "rgba(60, 60, 67, 0.16)", "blue": "#007AFF", "blue-tint": "rgba(0, 122, 255, 0.12)",
    "green": "#34C759", "orange": "#FF9500", "red": "#FF3B30", "teal": "#30B0C7",
    "green-text": "#248A3D", "orange-text": "#C93400", "red-text": "#D70015",
    "seg-track": "rgba(118, 118, 128, 0.12)", "seg-thumb": "#FFFFFF",
    "shadow": "0 1px 2px rgba(0, 0, 0, 0.04), 0 4px 16px rgba(0, 0, 0, 0.04)",
    "thumb-shadow": "0 3px 8px rgba(0, 0, 0, 0.12), 0 3px 1px rgba(0, 0, 0, 0.04)",
}
DARK = {
    "bg": "#000000", "card": "#1C1C1E", "fill": "#2C2C2E", "fill-2": "#2C2C2E",
    "label": "#FFFFFF", "secondary": "#8E8E93", "tertiary": "#48484A",
    "separator": "rgba(84, 84, 88, 0.6)", "blue": "#0A84FF", "blue-tint": "rgba(10, 132, 255, 0.2)",
    "green": "#30D158", "orange": "#FF9F0A", "red": "#FF453A", "teal": "#40C8E0",
    "green-text": "#30D158", "orange-text": "#FF9F0A", "red-text": "#FF453A",
    "seg-track": "rgba(118, 118, 128, 0.24)", "seg-thumb": "#636366",
    "shadow": "none",
    "thumb-shadow": "0 3px 8px rgba(0, 0, 0, 0.24)",
}

_CARD_COUNTER = "_ios_card_n"


def _vars(palette: dict) -> str:
    return "".join(f"--ios-{k}: {v};" for k, v in palette.items())


def _palette_css() -> str:
    """Light variables, overridden by dark ones when the app runs in dark mode.

    Streamlit reports the active theme through ``st.context.theme``; before the browser has sent it
    the system preference decides.
    """
    mode = getattr(getattr(st.context, "theme", None), "type", None)
    light = f":root {{{_vars(LIGHT)}}}"
    if mode == "dark":
        return f":root {{{_vars(DARK)}}}"
    if mode == "light":
        return light
    return f"{light} @media (prefers-color-scheme: dark) {{ :root {{{_vars(DARK)}}} }}"


_CSS = """
/* ---------- canvas, typography ---------- */
html, body, .stApp {font-family: var(--ios-font); -webkit-font-smoothing: antialiased;}
.stApp {background: var(--ios-bg); color: var(--ios-label);}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: var(--ios-font); color: var(--ios-label);}
.stApp h1 {font-size: 34px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.15;}
.stApp h2 {font-size: 22px; font-weight: 700; letter-spacing: -0.02em;}
.stApp h3 {font-size: 20px; font-weight: 600; letter-spacing: -0.015em;}
.stApp p, .stApp li {letter-spacing: -0.01em;}
[data-testid="stCaptionContainer"], .stApp small {color: var(--ios-secondary) !important;}
[data-testid="stWidgetLabel"] p {font-size: 13px; font-weight: 500; color: var(--ios-secondary);}
[data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p {font-size: 15px; font-weight: 400; color: var(--ios-label);}
.stApp a {color: var(--ios-blue); text-decoration: none;}
.stApp hr {border-color: var(--ios-separator);}

/* ---------- hide Streamlit chrome (the sidebar toggle stays usable) ---------- */
#MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], footer {display: none !important;}
[data-testid="stHeader"] {background: transparent; box-shadow: none; pointer-events: none;}
[data-testid="stHeader"] button {pointer-events: auto;}

/* ---------- layout ---------- */
[data-testid="stMainBlockContainer"] {max-width: var(--ios-max-width); padding: 2.6rem 1.25rem 4rem;}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] {padding: 2rem 1rem 3rem;}
  .stApp h1, .ios-title h1 {font-size: 30px !important;}
}

/* ---------- large title and grouped-section header ---------- */
.ios-title {margin: 0 0 18px;}
.ios-title .eyebrow {font-size: 13px; font-weight: 600; color: var(--ios-secondary); text-transform: uppercase;
                     letter-spacing: 0.02em;}
.ios-title h1 {font-size: 34px; font-weight: 700; letter-spacing: -0.025em; margin: 2px 0 2px; padding: 0;
               line-height: 1.12;}
.ios-title .subtitle {font-size: 17px; color: var(--ios-secondary); letter-spacing: -0.01em;}
.ios-section {font-size: 13px; font-weight: 400; color: var(--ios-secondary); text-transform: uppercase;
              letter-spacing: 0.02em; margin: 22px 16px 7px;}

/* ---------- inset grouped cards ---------- */
[class*="st-key-ios-card"], [data-testid="stMetric"], [data-testid="stExpander"] details, [data-testid="stForm"] {
  background: var(--ios-card) !important; border: none !important; border-radius: 16px !important;
  box-shadow: var(--ios-shadow);
}
[class*="st-key-ios-card"] {padding: 16px 16px !important;}
[data-testid="stForm"] {padding: 16px !important;}
[data-testid="stMetric"] {padding: 14px 16px 12px;}
[data-testid="stMetricLabel"] p {font-size: 13px; font-weight: 500; color: var(--ios-secondary);}
[data-testid="stMetricValue"] {font-size: 28px; font-weight: 700; letter-spacing: -0.02em;}
[data-testid="stExpander"] details {overflow: hidden;}
[data-testid="stExpander"] summary {padding: 12px 16px; font-weight: 600;}
[data-testid="stExpander"] summary:hover {color: inherit;}
[data-testid="stExpanderDetails"] {padding: 0 16px 14px;}

/* ---------- buttons ---------- */
.stApp button[kind="primary"], .stApp button[kind="secondary"], .stApp button[kind="primaryFormSubmit"],
.stApp button[kind="secondaryFormSubmit"] {
  border: none !important; border-radius: 999px; min-height: 44px; padding: 0 20px; font-weight: 600;
  font-size: 15px; letter-spacing: -0.01em; box-shadow: none !important;
  transition: opacity 0.15s ease, transform 0.1s ease;
}
.stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"] {background: var(--ios-blue); color: #FFF;}
.stApp button[kind="secondary"], .stApp button[kind="secondaryFormSubmit"] {background: var(--ios-blue-tint);
  color: var(--ios-blue);}
.stApp button[kind="primary"] p, .stApp button[kind="secondary"] p {font-weight: 600;}
.stApp button[kind="primary"]:hover, .stApp button[kind="secondary"]:hover,
.stApp button[kind="primaryFormSubmit"]:hover, .stApp button[kind="secondaryFormSubmit"]:hover {
  opacity: 0.85; color: inherit;}
.stApp button[kind="primary"]:hover {color: #FFF;}
.stApp button[kind="secondary"]:hover {color: var(--ios-blue);}
.stApp button[kind]:active {opacity: 0.6 !important; transform: scale(0.98);}
.stApp button[kind]:focus:not(:focus-visible) {box-shadow: none !important; outline: none;}
.stApp button[kind="tertiary"] {color: var(--ios-blue);}

/* ---------- text fields, selects, number inputs, uploader ---------- */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stTextAreaRootElement"],
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-testid="stDateInput"] [role="group"], [data-testid="stTimeInput"] [role="group"] {
  background: var(--ios-fill) !important; border: 1px solid transparent !important; border-radius: 10px !important;
  box-shadow: none !important; transition: border-color 0.15s ease;
}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stSelectbox"] [role="group"]:focus-within,
[data-testid="stMultiSelect"] [role="group"]:focus-within, [data-testid="stDateInput"] [role="group"]:focus-within,
[data-testid="stTimeInput"] [role="group"]:focus-within {border-color: var(--ios-blue) !important;}
.stApp input, .stApp textarea {background: transparent !important; outline: none !important; box-shadow: none !important;
  caret-color: var(--ios-blue);}
[data-testid="stNumberInputContainer"] button {background: transparent !important;}
[data-testid="stFileUploaderDropzone"] {background: var(--ios-fill-2); border: none; border-radius: 12px;}
[class*="st-key-ios-card"] [data-testid="stFileUploaderDropzone"] {background: var(--ios-fill);}
[data-baseweb="popover"] > div, [role="listbox"] {border-radius: 12px !important; box-shadow: 0 10px 30px rgba(0,0,0,.15);}

/* ---------- slider: thin track, white 28 px knob ---------- */
[data-testid="stSlider"] [data-orientation="horizontal"][style*="position: relative"] > div:first-child {
  height: 4px; border-radius: 2px;}
[data-testid="stSlider"] [style*="translate(-50%, -50%)"] {
  width: 28px; height: 28px; background: #FFF !important; border: none;
  box-shadow: 0 0.5px 4px rgba(0, 0, 0, 0.12), 0 6px 13px rgba(0, 0, 0, 0.12) !important;}
[data-testid="stSliderThumbValue"] {top: -26px !important;}
[data-testid="stSliderThumbValue"] p {color: var(--ios-secondary); font-size: 13px; font-weight: 500;}
[data-testid="stSlider"] [role="group"] {margin-top: 14px;}

/* ---------- switches (st.toggle) ---------- */
[data-testid="stCheckbox"]:has(input[role="switch"]) label {align-items: center; gap: 12px;}
[data-testid="stCheckbox"]:has(input[role="switch"]) label > span + div {
  width: 51px; min-width: 51px; height: 31px; border-radius: 999px; background: var(--ios-fill) !important;
  border: none; transition: background 0.2s ease;}
[data-testid="stCheckbox"]:has(input[role="switch"]) label > span + div > div {
  width: 27px; height: 27px; background: #FFF !important; box-shadow: 0 3px 8px rgba(0,0,0,.15), 0 1px 1px rgba(0,0,0,.16);}
[data-testid="stCheckbox"][data-selected="true"]:has(input[role="switch"]) label > span + div {
  background: var(--ios-green) !important;}
[data-testid="stCheckbox"]:has(input[role="switch"]) {padding: 2px 0;}

/* ---------- segmented controls: st.segmented_control, st.tabs and horizontal st.radio ---------- */
[data-testid="stButtonGroup"] [role="radiogroup"], [data-testid="stTabs"] [role="tablist"],
[data-testid="stRadioGroup"][aria-orientation="horizontal"] {
  display: flex; gap: 0; padding: 2px; border-radius: 9px; background: var(--ios-seg-track); border: none;
  flex-wrap: nowrap; box-shadow: none;}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"], [data-testid="stTabs"] [role="tab"],
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] {
  flex: 1 1 0; justify-content: center; min-height: 30px; height: auto; margin: 0; padding: 4px 12px;
  border: none !important; border-radius: 7px !important; background: transparent !important;
  box-shadow: none !important; color: var(--ios-label) !important; transition: background 0.2s ease;}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p, [data-testid="stTabs"] [role="tab"] p,
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] p {
  font-size: 13px; font-weight: 500; margin: 0; color: var(--ios-label);}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"][data-selected="true"] {
  background: var(--ios-seg-thumb) !important; box-shadow: var(--ios-thumb-shadow) !important;}
[data-testid="stButtonGroup"] button[aria-checked="true"] p, [data-testid="stTabs"] [aria-selected="true"] p,
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-selected="true"] p {font-weight: 600;}
[data-testid="stTabs"] .react-aria-SelectionIndicator, [data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] > div > div:first-child {
  display: none !important;}
[data-testid="stTabs"] [role="tablist"] {margin-bottom: 18px; overflow-x: auto; scrollbar-width: none;}
[data-testid="stTabs"] [role="tab"] {white-space: nowrap;}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] > div {flex: 1 1 0;}

/* ---------- vertical st.radio: inset list with a checkmark ---------- */
[data-testid="stRadioGroup"][aria-orientation="vertical"] {gap: 0; background: var(--ios-card); border-radius: 12px;
  overflow: hidden; width: 100%;}
[class*="st-key-ios-card"] [data-testid="stRadioGroup"][aria-orientation="vertical"] {background: transparent;}
[data-testid="stElementContainer"]:has([data-testid="stRadioGroup"][aria-orientation="vertical"]),
[data-testid="stRadio"]:has([aria-orientation="vertical"]), [data-testid="stRadioGroup"][aria-orientation="vertical"] > div,
[data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"] > div {width: 100% !important;}
[data-testid="stRadioGroup"][aria-orientation="vertical"] > div + div [data-testid="stRadioOption"] {
  border-top: 0.5px solid var(--ios-separator);}
[data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"] {
  width: 100%; padding: 11px 14px; margin: 0; position: relative;}
[class*="st-key-ios-card"] [data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"] {
  padding-left: 0; padding-right: 0;}
[data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"] > div > div:first-child {
  display: none;}
[data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"] p {font-size: 15px;}
[data-testid="stRadioGroup"][aria-orientation="vertical"] [data-testid="stRadioOption"][data-selected="true"]::after {
  content: ""; position: absolute; right: 16px; top: 50%; width: 6px; height: 12px; margin-top: -8px;
  border: solid var(--ios-blue); border-width: 0 2.2px 2.2px 0; transform: rotate(45deg);}
[class*="st-key-ios-card"] [data-testid="stRadioGroup"][aria-orientation="vertical"] [data-selected="true"]::after {
  right: 4px;}

/* ---------- tables, dataframes, media, feedback ---------- */
[data-testid="stTable"] > div {background: var(--ios-card); border-radius: 12px; overflow: hidden; border: none;
  box-shadow: var(--ios-shadow);}
[class*="st-key-ios-card"] [data-testid="stTable"] > div {box-shadow: none;}
[data-testid="stTableStyledTable"] {border: none; font-size: 15px;}
[data-testid="stTableStyledTable"] th, [data-testid="stTableStyledTable"] td {
  border: none; border-bottom: 0.5px solid var(--ios-separator); padding: 10px 14px;}
[data-testid="stTableStyledTable"] tr:last-child th, [data-testid="stTableStyledTable"] tr:last-child td {
  border-bottom: none;}
[data-testid="stTableStyledTable"] thead th {background: transparent; color: var(--ios-secondary); font-size: 13px;
  font-weight: 500;}
[data-testid="stTableStyledTable"] thead th p {font-weight: 500;}
[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}
[data-testid="stImage"] img {border-radius: 12px;}
[data-testid="stAlert"] > div {border-radius: 12px; border: none;}
[data-testid="stProgress"] > div > div {height: 4px; border-radius: 2px; background: var(--ios-fill);}
[data-testid="stToast"] {border-radius: 14px; box-shadow: 0 10px 30px rgba(0,0,0,.15);}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {border-right: 0.5px solid var(--ios-separator);}
[data-testid="stSidebar"] [data-testid="stExpander"] details {box-shadow: none;}

/* ---------- scrollbars ---------- */
::-webkit-scrollbar {width: 8px; height: 8px;}
::-webkit-scrollbar-thumb {background: var(--ios-tertiary); border-radius: 4px;}
::-webkit-scrollbar-track {background: transparent;}
"""


def apply_ios_theme(mobile_frame: bool = False, max_width: int = 1180) -> None:
    """Inject the iOS stylesheet. Call once per run, before any other element.

    mobile_frame: constrain the page to a centred 480 px column (a phone-width layout on desktop too).
    max_width: page width cap when ``mobile_frame`` is off; the layout reflows below 640 px.
    """
    st.session_state[_CARD_COUNTER] = 0
    width = 480 if mobile_frame else max_width
    st.markdown(f"<style>{_palette_css()} :root {{--ios-font: {FONT_STACK}; --ios-max-width: {width}px;}}"
                f"{_CSS}</style>", unsafe_allow_html=True)


def ios_card(key: str | None = None):
    """An inset-grouped card: ``with ios_card(): ...``."""
    if key is None:
        st.session_state[_CARD_COUNTER] = st.session_state.get(_CARD_COUNTER, 0) + 1
        key = str(st.session_state[_CARD_COUNTER])
    return st.container(border=True, key=f"ios-card-{key}")


def large_title(title: str, subtitle: str | None = None, eyebrow: str | None = None, container=st) -> None:
    """iOS 'Large Title' page header with optional eyebrow and subtitle."""
    parts = [f"<div class='eyebrow'>{html.escape(eyebrow)}</div>" if eyebrow else "",
             f"<h1>{html.escape(title)}</h1>",
             f"<div class='subtitle'>{html.escape(subtitle)}</div>" if subtitle else ""]
    container.markdown(f"<div class='ios-title'>{''.join(parts)}</div>", unsafe_allow_html=True)


def section_header(text: str, container=st) -> None:
    """Small grey caption above a grouped card, as in iOS Settings."""
    container.markdown(f"<div class='ios-section'>{html.escape(text)}</div>", unsafe_allow_html=True)
