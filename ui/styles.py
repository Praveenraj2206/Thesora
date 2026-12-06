"""Visual design for the Thesora UI: light ("paper") and dark ("ink") palettes plus all CSS.

Streamlit has one theme per app, so both palettes are applied with CSS custom properties that
override Streamlit's own colours. ``build_css(mode)`` returns the <style> block for one mode.
"""
from __future__ import annotations

LIGHT = "light"
DARK = "dark"

PALETTES: dict[str, dict[str, str]] = {
    LIGHT: {  # warm paper, ink text, deep indigo accent
        "bg": "#F7F5F0",
        "surface": "#FFFFFF",
        "surface-2": "#FBFAF7",
        "sidebar": "#F0ECE3",
        "text": "#1E2230",
        "muted": "#6A6F7C",
        "faint": "#9A9EA8",
        "border": "#E4DED2",
        "accent": "#3446A6",
        "accent-strong": "#27368A",
        "accent-soft": "#ECEEF9",
        "accent-ink": "#FFFFFF",
        "good": "#2E7D5B",
        "good-soft": "#E7F3EC",
        "warn": "#A8661A",
        "warn-soft": "#FBF1E2",
        "bad": "#B2443A",
        "bad-soft": "#FBEAE7",
        "shadow": "0 1px 2px rgba(30,34,48,.04), 0 4px 16px rgba(30,34,48,.06)",
        "shadow-sm": "0 1px 2px rgba(30,34,48,.06)",
        "shadow-lg": "0 2px 6px rgba(30,34,48,.06), 0 12px 32px rgba(30,34,48,.10)",
        "ring": "0 0 0 3px rgba(52,70,166,.22)",
        "code": "#F2EFE8",
    },
    DARK: {  # deep ink, soft paper text, periwinkle accent
        "bg": "#121419",
        "surface": "#1A1D24",
        "surface-2": "#1F232B",
        "sidebar": "#16181E",
        "text": "#E7E5DF",
        "muted": "#A0A5B0",
        "faint": "#727884",
        "border": "#2B303A",
        "accent": "#8E9CF5",
        "accent-strong": "#AAB5FF",
        "accent-soft": "#242A45",
        "accent-ink": "#121419",
        "good": "#5BBE8E",
        "good-soft": "#1C2E26",
        "warn": "#E3AA55",
        "warn-soft": "#33291A",
        "bad": "#E58276",
        "bad-soft": "#3A2220",
        "shadow": "0 1px 2px rgba(0,0,0,.3), 0 6px 20px rgba(0,0,0,.25)",
        "shadow-sm": "0 1px 2px rgba(0,0,0,.35)",
        "shadow-lg": "0 2px 8px rgba(0,0,0,.35), 0 14px 36px rgba(0,0,0,.35)",
        "ring": "0 0 0 3px rgba(142,156,245,.28)",
        "code": "#23272F",
    },
}

FONTS_URL = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&"
    "family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=JetBrains+Mono:wght@400;500&display=swap"
)

_BASE_CSS = """
@import url('__FONTS__');

:root, .stApp { color-scheme: __SCHEME__; }
.stApp {
  background: var(--bg);
  color: var(--text);
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
/* Hide Streamlit's menu, deploy button and status widget, but NOT the toolbar itself: the button
   that re-opens a collapsed sidebar (stExpandSidebarButton) lives inside it. */
[data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stToolbarActions"],
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"] { display: none; }
[data-testid="stToolbar"] { background: transparent; }
[data-testid="stExpandSidebarButton"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px; box-shadow: var(--shadow);
}
[data-testid="stExpandSidebarButton"]:hover { border-color: var(--accent); }
[data-testid="stExpandSidebarButton"] svg { color: var(--accent) !important; }
.block-container { max-width: 980px; padding-top: 2.2rem; padding-bottom: 1rem; }

/* typography */
.stApp p, .stApp li, .stApp label, .stApp span, .stApp td, .stApp th,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] { color: var(--text); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif;
  color: var(--text); letter-spacing: -0.01em;
}
[data-testid="stMarkdownContainer"] h2 { font-size: 1.15rem; margin-top: 1.1rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
.stApp a { color: var(--accent); }
.stApp code { background: var(--code); color: var(--text); border-radius: 4px; }
hr { border-color: var(--border) !important; }

/* sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: var(--sidebar); }
[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
[data-testid="stSidebarContent"] { padding-top: 0; }
[data-testid="stSidebarHeader"] { height: 2.2rem; padding-top: .6rem; }
[data-testid="stBottomBlockContainer"] { max-width: 980px; }
[data-testid="stSidebarCollapseButton"] svg { color: var(--muted); }

/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  background: var(--surface); color: var(--text); border: 1px solid var(--border);
  border-radius: 10px; font-weight: 500; box-shadow: none; transition: all .15s ease;
}
.stButton > button:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--accent); color: var(--accent); background: var(--accent-soft);
}
.stButton > button:disabled { opacity: .45; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--accent) !important; color: var(--accent-ink) !important; border-color: var(--accent) !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: var(--accent-strong) !important; border-color: var(--accent-strong) !important;
}
.stButton > button[kind="primary"] p { color: var(--accent-ink) !important; }
.stButton > button p { color: inherit; }

/* segmented control (mode switch) */
[data-testid="stButtonGroup"] button {
  background: var(--surface); color: var(--muted); border-color: var(--border);
}
[data-testid="stButtonGroup"] button p { color: inherit; }
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
[data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: var(--accent-soft); color: var(--accent); border-color: var(--accent);
}

/* inputs */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface); border: 1.5px dashed var(--border); border-radius: 12px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--muted); }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div {
  background: var(--surface-2) !important; border-radius: 8px; color: var(--text);
}
[data-testid="stFileUploaderFile"] svg { color: var(--muted); }
[data-testid="stFileChip"] { background: var(--surface-2) !important; border: 1px solid var(--border); }
[data-testid="stFileChip"] * { color: var(--muted) !important; }
[data-testid="stFileChipName"], [data-testid="stFileChipName"] * { color: var(--text) !important; }
[data-testid="stFileChip"] svg { color: var(--muted) !important; }
[data-testid="stTextAreaRootElement"] {
  background: var(--surface-2) !important; border: 1px solid var(--border) !important; border-radius: 10px !important;
}
[data-testid="stTextAreaRootElement"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stFileUploaderFileName"], [data-testid="stFileUploaderFile"] small { color: var(--text); }
[data-testid="stFileUploaderFile"] svg, [data-testid="stFileUploaderDeleteBtn"] svg { color: var(--muted); }
[data-testid="stFileUploader"] section button { border-radius: 8px; }
[data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="base-input"] {
  background: var(--surface) !important; border-color: var(--border) !important; border-radius: 10px !important;
}
[data-testid="stTextArea"] textarea, [data-testid="stTextArea"] > div > div,
[data-baseweb="textarea"] textarea, [data-baseweb="input"] input {
  background: var(--surface) !important; color: var(--text) !important; caret-color: var(--accent);
}
textarea::placeholder, input::placeholder { color: var(--faint) !important; }
/* toggles */
[data-testid="stToggle"] label p, [data-testid="stCheckbox"] label p { color: var(--muted); font-size: .9rem; }

/* alerts */
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stAlertContainer"] { background: var(--surface-2); border: 1px solid var(--border); color: var(--text); }
[data-testid="stAlertContainer"] p { color: var(--text); }

/* bordered containers become cards */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][class*="border"],
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {
  border-color: var(--border) !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div .th-card-mark),
div:has(> .stElementContainer .th-card-mark) {
  background: var(--surface); border: 1px solid var(--border) !important; border-radius: 16px !important;
  box-shadow: var(--shadow);
}

/* tables (synthesis) */
/* Wide tables (6+ papers, long model names) stay inside the chat column: cells wrap, and anything
   still too wide scrolls inside the card instead of pushing the page sideways. */
[data-testid="stMarkdownContainer"]:has(table) { max-width: 100%; overflow-x: auto; }
[data-testid="stMarkdownContainer"] table {
  border-collapse: collapse; width: 100%; max-width: 100%; table-layout: fixed;
  font-size: .9rem; margin: .4rem 0 1rem;
}
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td {
  overflow-wrap: anywhere; word-break: break-word; hyphens: auto;
}
[data-testid="stMarkdownContainer"] th:first-child { width: 22%; }
[data-testid="stMarkdownContainer"] th {
  background: var(--accent-soft); color: var(--text); text-align: left; font-weight: 600;
  border: 1px solid var(--border); padding: .55rem .7rem;
}
[data-testid="stMarkdownContainer"] td { border: 1px solid var(--border); padding: .55rem .7rem; vertical-align: top; }
[data-testid="stMarkdownContainer"] tr:nth-child(even) td { background: var(--surface-2); }

/* refusal: the closest passage, quoted (not an answer) */
.th-closest { margin:.6rem 0 .2rem; padding:.6rem .8rem; border-left:3px solid var(--border); background:var(--surface-2);
  border-radius:8px; font-size:.9rem; line-height:1.55; color:var(--text); }
.th-closest-label { font-size:.75rem; color:var(--muted); margin-bottom:.25rem; }
.cite[title] { cursor: help; }

/* citations pop-up */
[data-testid="stPopoverBody"] { width: min(560px, 92vw); max-height: 70vh; overflow-y: auto; }
.th-cite-head { display:flex; justify-content:space-between; gap:.6rem; align-items:baseline; margin-top:.7rem;
  padding-top:.6rem; border-top:1px solid var(--border); font-size:.9rem; }
.th-cite-head em { font-style:normal; flex:1; }
.th-cite-head span { color: var(--muted); font-size:.78rem; white-space:nowrap; }
.th-cite-text { font-size:.86rem !important; line-height:1.5; }
/* sidebar: the uploader's file list shows about three files, scroll for the rest */
[data-testid="stSidebar"] [data-testid="stFileChips"] { max-height: 9.6rem; overflow-y: auto; }

/* readable source passages */
.th-src-read { padding:0 !important; border:0 !important; font-size:.95rem; line-height:1.6; }
.th-src-read p { margin:0 0 .55rem; }
.th-src-read .th-src-heading strong { font-weight:650; letter-spacing:.01em; }
.th-src-read .th-src-more { opacity:.6; }
.th-src-read mark { background: #fff176; color: #1d1d1b; padding: 0 1px; border-radius: 2px; }

/* -------- Thesora components -------- */
.th-card-mark { display: none; }
.stElementContainer:has(.th-card-mark), [data-testid="stElementContainer"]:has(.th-card-mark) { display: none; }
.th-brand { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 .1rem; }
.th-logo {
  width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; flex: none;
  background: linear-gradient(145deg, #4a5fd1 0%, #3446A6 55%, #26337d 100%); color: #fff;
  box-shadow: 0 6px 16px rgba(52,70,166,.32), inset 0 1px 0 rgba(255,255,255,.25);
}
.th-logo svg { width: 24px; height: 24px; display: block; }
.th-wordmark { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.55rem; font-weight: 600; color: var(--text); line-height: 1.1; }
.th-tagline { color: var(--muted); font-size: .82rem; }
.th-hero h1 { font-size: 2rem; margin: 0 0 .25rem; padding: 0; }
.th-hero p { color: var(--muted); margin: 0 0 .9rem; font-size: .98rem; }
.th-eyebrow {
  font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .7rem; letter-spacing: .12em;
  text-transform: uppercase; color: var(--faint); margin: 1.1rem 0 .45rem;
}
.th-pill {
  display: inline-flex; align-items: center; gap: .4rem; padding: .28rem .65rem; border-radius: 999px;
  font-size: .78rem; font-weight: 500; border: 1px solid var(--border); background: var(--surface); color: var(--muted);
}
.th-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--faint); display: inline-block; }
.th-pill.good { color: var(--good); background: var(--good-soft); border-color: transparent; }
.th-pill.good .th-dot { background: var(--good); }
.th-pill.warn { color: var(--warn); background: var(--warn-soft); border-color: transparent; }
.th-pill.warn .th-dot { background: var(--warn); }
.th-pill.bad { color: var(--bad); background: var(--bad-soft); border-color: transparent; }
.th-pill.bad .th-dot { background: var(--bad); }

.th-doc {
  display: flex; gap: .6rem; align-items: flex-start; padding: .6rem .7rem; margin-bottom: .45rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
}
.th-doc-icon {
  flex: none; width: 26px; height: 32px; border-radius: 4px; background: var(--accent-soft); color: var(--accent);
  font-size: .55rem; font-weight: 600; display: grid; place-items: center; font-family: 'JetBrains Mono', monospace;
}
.th-doc-name { font-size: .86rem; font-weight: 500; color: var(--text); word-break: break-all; }
.th-doc-meta { font-size: .75rem; color: var(--muted); }
.th-empty { color: var(--faint); font-size: .85rem; padding: .3rem 0; }
.th-stat { color: var(--muted); font-size: .8rem; margin-top: .3rem; }

.th-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin-top: 1.2rem; }
.th-step { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 1rem; box-shadow: var(--shadow); }
.th-step-n { font-family: 'JetBrains Mono', monospace; color: var(--accent); font-size: .75rem; }
.th-step-t { font-weight: 600; margin: .3rem 0 .2rem; color: var(--text); }
.th-step-d { color: var(--muted); font-size: .85rem; line-height: 1.45; }
.th-legend { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; }
@media (max-width: 760px) { .th-steps { grid-template-columns: 1fr; } }

.th-q { display: flex; justify-content: flex-end; margin: 1.4rem 0 .6rem; }
.th-q-bubble {
  max-width: 80%; background: var(--accent-soft); color: var(--text); padding: .7rem 1rem;
  border-radius: 16px 16px 4px 16px; font-size: .97rem; line-height: 1.5;
}
.th-q-mode {
  display: block; font-family: 'JetBrains Mono', monospace; font-size: .66rem; letter-spacing: .1em;
  text-transform: uppercase; color: var(--accent); margin-bottom: .2rem;
}
.th-answer-head { display: flex; align-items: center; justify-content: space-between; gap: .6rem; flex-wrap: wrap; margin-bottom: .2rem; }
.th-answer-label { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; font-size: 1.02rem; color: var(--text); }
.th-meta { color: var(--faint); font-size: .76rem; font-family: 'JetBrains Mono', monospace; }

.cite {
  display: inline-block; min-width: 1.25rem; padding: 0 .32rem; margin: 0 .08rem; border-radius: 6px;
  background: var(--accent-soft); color: var(--accent); font-size: .74rem; font-weight: 600; line-height: 1.35rem;
  text-align: center; vertical-align: .08rem; font-family: 'JetBrains Mono', monospace;
}
.cite.unverified { background: var(--warn-soft); color: var(--warn); }

.th-conf { margin: .9rem 0 .2rem; }
.th-conf-top { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); margin-bottom: .3rem; }
.th-conf-top b { color: var(--text); font-weight: 600; }
.th-conf-track { height: 7px; border-radius: 999px; background: var(--border); overflow: hidden; }
.th-conf-fill { height: 100%; border-radius: 999px; }
.th-conf-fill.good { background: var(--good); } .th-conf-fill.warn { background: var(--warn); } .th-conf-fill.bad { background: var(--bad); }

.th-notice {
  display: flex; gap: .75rem; align-items: flex-start; padding: .85rem 1rem; border-radius: 12px;
  border: 1px solid var(--border); background: var(--surface-2); margin: .3rem 0;
}
.th-notice-icon { flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; font-weight: 700; font-size: .85rem; }
.th-notice.warn .th-notice-icon { background: var(--warn-soft); color: var(--warn); }
.th-notice.bad .th-notice-icon { background: var(--bad-soft); color: var(--bad); }
.th-notice.info .th-notice-icon { background: var(--accent-soft); color: var(--accent); }
.th-notice.good .th-notice-icon { background: var(--good-soft); color: var(--good); }
.th-notice-title { font-weight: 600; color: var(--text); font-size: .92rem; }
.th-notice-body { color: var(--muted); font-size: .87rem; line-height: 1.45; }

.th-sources-title {
  font-family: 'JetBrains Mono', monospace; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--faint); margin: 1.1rem 0 .5rem;
}
.th-footer { color: var(--faint); font-size: .74rem; margin-top: 1.4rem; line-height: 1.5; }

/* v2 compact layout: pinned mode bar, sticky side panel, small source dropdowns */
.st-key-th_modebar { background: var(--bg); padding: .45rem 0 .35rem; border-bottom: 1px solid var(--border); }
[data-testid="stLayoutWrapper"]:has(> .st-key-th_modebar) { position: sticky; top: 0; z-index: 60; background: var(--bg); }
/* message bar: pinned to the bottom of the chat column, so it never runs under the side panel */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-th_composer"]), [class*="st-key-th_composer"] {
  position: sticky; bottom: 0; z-index: 55; background: var(--bg); padding: .5rem 0 1rem; }
[class*="st-key-th_composer"] [data-testid="stForm"] { border: 1px solid var(--border); border-radius: 14px; background: var(--surface);
  padding: .35rem .5rem; box-shadow: var(--shadow); }
[class*="st-key-th_composer"] [data-testid="stBaseButton-primaryFormSubmit"], [class*="st-key-th_composer"] [data-testid="stBaseButton-primaryFormSubmit"] p {
  color: #ffffff !important; font-size: 1.05rem; }
[class*="st-key-th_composer"] [data-testid="stTextInputRootElement"], [class*="st-key-th_composer"] [data-baseweb="input"] {
  border: 0 !important; background: transparent !important; }
/* send is first in the HTML (so Enter sends) but shown last: [ text box ] [ ✨ ] [ ➤ ] */
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] > div:nth-child(1) { order: 3; }
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] > div:nth-child(2) { order: 1; }
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] > div:nth-child(3) { order: 2; }
.th-chip { display: inline-block; font-size: .82rem; padding: .2rem .6rem; margin: .1rem .3rem .3rem 0;
  border: 1px solid var(--border); border-radius: 999px; background: var(--surface-2); color: var(--text); }
[data-testid="stExpander"] details { border: 1px solid var(--border) !important; border-radius: 12px !important;
  background: var(--surface-2) !important; margin-bottom: .45rem; }
[data-testid="stExpander"] summary { padding: .45rem .8rem !important; font-size: .86rem; color: var(--text) !important; }
[data-testid="stExpander"] summary p { color: var(--text) !important; }
[data-testid="stExpander"] svg { color: var(--muted) !important; }
[data-testid="stPopoverButton"] { border: 0 !important; background: transparent !important; font-size: 1.2rem; }
[data-testid="stPopoverBody"] { background: var(--surface) !important; color: var(--text); max-width: 460px; }
.stButton > button { min-height: 2rem; padding: .2rem .7rem; font-size: .85rem; }

/* ============================================================== design system (v3) ==============
   Same palette; one scale for radius, elevation and motion. Later rules refine the ones above. */
:root { --r-sm: 8px; --r-md: 12px; --r-lg: 16px; --r-pill: 999px; --ease: cubic-bezier(.2,.7,.2,1); }
.stApp { -webkit-font-smoothing: antialiased; }
::selection { background: var(--accent-soft); color: var(--text); }
*::-webkit-scrollbar { width: 10px; height: 10px; }
*::-webkit-scrollbar-thumb { background: var(--border); border-radius: var(--r-pill); border: 3px solid transparent;
  background-clip: content-box; }
*::-webkit-scrollbar-thumb:hover { background: var(--faint); background-clip: content-box; }
@keyframes th-rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes th-shimmer { 0% { background-position: -400px 0; } 100% { background-position: 400px 0; } }
@keyframes th-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }

/* buttons: primary (accent fill), secondary (outlined surface), tertiary (ghost, in the answer toolbar) */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button,
[data-testid="stFormSubmitButton"] > button {
  border-radius: var(--r-sm); transition: background .15s var(--ease), border-color .15s var(--ease),
  color .15s var(--ease), transform .08s var(--ease), box-shadow .15s var(--ease); }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  box-shadow: var(--shadow-sm); }
.stButton > button:active, .stDownloadButton > button:active, [data-testid="stFormSubmitButton"] > button:active {
  transform: scale(.98); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible, [data-testid="stPopover"] button:focus-visible,
[data-testid="stFormSubmitButton"] > button:focus-visible { outline: none; box-shadow: var(--ring); border-color: var(--accent); }
.stButton > button:disabled, [data-testid="stFormSubmitButton"] > button:disabled { opacity: .45; cursor: not-allowed; }
.stDownloadButton > button { background: var(--surface); color: var(--text); border: 1px solid var(--border); font-size: .85rem; }
.stDownloadButton > button:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }

/* buttons wrapped in a tooltip (help=...) are not direct children of .stButton: style them too */
.stButton button:where(:not([kind="primary"]):not([data-testid="stBaseButton-primary"])),
.stDownloadButton button, [data-testid="stPopoverBody"] .stButton button:where(:not([kind="primary"])) {
  background: var(--surface); color: var(--text); border: 1px solid var(--border); }
.stButton button:where(:not([kind="primary"]):not([data-testid="stBaseButton-primary"])):hover,
.stDownloadButton button:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
.stButton button p, .stDownloadButton button p { color: inherit; }

/* inputs: one focus ring */
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within { box-shadow: var(--ring); border-color: var(--accent) !important; }

/* sidebar */
[data-testid="stSidebarContent"] { padding: 0 .35rem 1.5rem; }
.th-brand { padding: .2rem .1rem .3rem; }

.th-eyebrow { display: flex; align-items: center; gap: .45rem; padding-top: .9rem; border-top: 1px solid var(--border);
  margin-top: 1.1rem; }
.th-eyebrow span { font-size: .85rem; filter: saturate(.6); }
[data-testid="stSidebar"] .stButton > button { justify-content: center; }
.th-doc { transition: border-color .15s var(--ease), box-shadow .15s var(--ease), transform .15s var(--ease); }
.th-doc:hover { border-color: var(--accent); box-shadow: var(--shadow-sm); transform: translateY(-1px); }
.th-doc-icon { background: linear-gradient(160deg, var(--accent-soft), var(--surface-2)); border: 1px solid var(--border); }
[data-testid="stFileUploaderDropzone"] { transition: border-color .15s var(--ease), background .15s var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { background: var(--accent-soft); }

/* hero + mode tabs */
.th-hero-eyebrow { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; font-family: 'JetBrains Mono', monospace;
  font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); margin-bottom: .35rem; }
.th-hero-chip { display: inline-flex; align-items: center; gap: .35rem; letter-spacing: 0; text-transform: none;
  font-family: 'Inter', sans-serif; font-size: .76rem; padding: .15rem .55rem; border-radius: var(--r-pill);
  border: 1px solid var(--border); color: var(--muted); background: var(--surface); }
.th-hero-chip.good { color: var(--good); background: var(--good-soft); border-color: transparent; }
.th-hero-chip.good .th-dot { background: var(--good); }
.th-hero h1 { font-size: 2.1rem; letter-spacing: -0.02em; }
[data-testid="stButtonGroup"] button { border-radius: var(--r-sm) !important; font-weight: 500; transition: all .15s var(--ease); }
[data-testid="stButtonGroup"] button:hover { color: var(--accent); }
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"], [data-testid="stButtonGroup"] button[aria-checked="true"] {
  box-shadow: inset 0 -2px 0 var(--accent); font-weight: 600; }

/* empty state */
.th-step { transition: transform .2s var(--ease), box-shadow .2s var(--ease), border-color .2s var(--ease); }
.th-step:hover { transform: translateY(-2px); box-shadow: var(--shadow-lg); border-color: var(--accent-soft); }
.th-step-top { display: flex; align-items: center; justify-content: space-between; }
.th-step-icon { width: 34px; height: 34px; border-radius: var(--r-sm); display: grid; place-items: center; font-size: 1rem;
  background: var(--accent-soft); }
.th-step.done { border-color: var(--good-soft); }
.th-step.done .th-step-n { color: var(--good); }
.th-step.done .th-step-icon { background: var(--good-soft); }

/* chat: question (right, with avatar) and answer (card with assistant header) */
.th-q { align-items: flex-end; gap: .55rem; animation: th-rise .25s var(--ease); }
.th-q-bubble { box-shadow: var(--shadow-sm); border: 1px solid var(--border); }
.th-avatar { flex: none; width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center;
  font-size: .68rem; font-weight: 600; }
.th-avatar-user { background: var(--surface); color: var(--muted); border: 1px solid var(--border); }
.th-avatar-bot { background: var(--accent); color: var(--accent-ink); border-radius: var(--r-sm);
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1rem; }
.th-answer-head { margin-bottom: .55rem; }
.th-answer-who { display: flex; align-items: center; gap: .6rem; }
.th-answer-sub { color: var(--faint); font-size: .74rem; }
.th-meta { padding: .12rem .5rem; border-radius: var(--r-pill); background: var(--surface-2); border: 1px solid var(--border); }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div .th-card-mark),
div:has(> .stElementContainer .th-card-mark) { border-radius: var(--r-lg) !important; animation: th-rise .3s var(--ease);
  transition: box-shadow .2s var(--ease); }
div:has(> .stElementContainer .th-card-mark):hover { box-shadow: var(--shadow-lg); }
div:has(> .stElementContainer .th-card-mark) [data-testid="stMarkdownContainer"] p,
div:has(> .stElementContainer .th-card-mark) [data-testid="stMarkdownContainer"] li { line-height: 1.68; font-size: .98rem; }
[data-testid="stMarkdownContainer"] ul, [data-testid="stMarkdownContainer"] ol { padding-left: 1.2rem; }
[data-testid="stMarkdownContainer"] pre { background: var(--code); border: 1px solid var(--border); border-radius: var(--r-sm); }
.cite { transition: background .15s var(--ease), color .15s var(--ease); }
.cite:hover { background: var(--accent); color: var(--accent-ink); }

/* answer toolbar: tertiary (ghost) buttons, separated from the text by a hairline */
[class*="st-key-th_actions_"] { border-top: 1px solid var(--border); padding-top: .6rem; margin-top: .4rem; }
[class*="st-key-th_actions_"] .stButton button, [class*="st-key-th_actions_"] [data-testid="stPopover"] button {
  background: transparent; border-color: transparent; color: var(--muted); font-size: .84rem; }
[class*="st-key-th_actions_"] .stButton button p, [class*="st-key-th_actions_"] [data-testid="stPopover"] button p { color: inherit; }
[class*="st-key-th_actions_"] .stButton button:hover, [class*="st-key-th_actions_"] [data-testid="stPopover"] button:hover {
  background: var(--accent-soft); color: var(--accent); border-color: transparent; }
[class*="st-key-th_actions_"] [data-testid="stPopoverButton"] { font-size: .84rem; }
/* each action takes its natural width on one line; they wrap as whole buttons only when the column is narrow */
[class*="st-key-th_actions_"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: .2rem .35rem !important; }
[class*="st-key-th_actions_"] [data-testid="stHorizontalBlock"] > div { flex: 0 0 auto !important; width: auto !important;
  min-width: 0 !important; }
[class*="st-key-th_actions_"] button { padding: .3rem .6rem !important; width: auto !important; }
[class*="st-key-th_actions_"] button p, [class*="st-key-th_actions_"] button div { white-space: nowrap !important;
  overflow: visible !important; text-overflow: clip !important; line-height: 1.25; }

/* pop-ups and expanders */
[data-testid="stPopoverBody"] { border: 1px solid var(--border) !important; border-radius: var(--r-md) !important;
  box-shadow: var(--shadow-lg) !important; animation: th-rise .18s var(--ease); }
[data-testid="stExpander"] details { transition: background .15s var(--ease), border-color .15s var(--ease); }
[data-testid="stExpander"] details:hover { border-color: var(--accent-soft) !important; }

/* loading skeleton */
.th-loading { background: var(--surface); border: 1px solid var(--border); border-radius: var(--r-lg); padding: 1rem 1.1rem;
  box-shadow: var(--shadow); margin: .6rem 0; animation: th-rise .2s var(--ease); }
.th-loading-head { display: flex; align-items: center; gap: .55rem; margin-bottom: .8rem; }
.th-loading-label { font-weight: 500; color: var(--text); font-size: .9rem; }
.th-loading-time { margin-left: auto; font-family: 'JetBrains Mono', monospace; font-size: .75rem; color: var(--faint); }
.th-spinner { width: 14px; height: 14px; border-radius: 50%; border: 2px solid var(--accent-soft); border-top-color: var(--accent);
  animation: th-spin .8s linear infinite; }
.th-skel { height: 10px; border-radius: var(--r-pill); margin: .45rem 0;
  background: linear-gradient(90deg, var(--surface-2) 0%, var(--border) 40%, var(--surface-2) 80%); background-size: 800px 100%;
  animation: th-shimmer 1.3s linear infinite; }

/* message bar */
[class*="st-key-th_composer"] [data-testid="stForm"] { border-radius: var(--r-lg); transition: box-shadow .15s var(--ease), border-color .15s var(--ease); }
[class*="st-key-th_composer"] [data-testid="stForm"]:focus-within { border-color: var(--accent); box-shadow: var(--ring), var(--shadow); }
[class*="st-key-th_composer"] [data-baseweb="input"]:focus-within { box-shadow: none; }
/* one line at every width: the box stretches, ✨ and ➤ are fixed 44px squares so their icons never clip */
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .45rem; align-items: center; }
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] > div { min-width: 0 !important; width: auto !important;
  flex: 0 0 2.75rem !important; }
[class*="st-key-th_composer"] [data-testid="stHorizontalBlock"] > div:nth-child(2) { flex: 1 1 auto !important; }
[class*="st-key-th_composer"] [data-testid="stFormSubmitButton"] > button { width: 2.75rem; min-width: 2.75rem; height: 2.5rem;
  min-height: 2.5rem; padding: 0 !important; border-radius: var(--r-md); font-size: 1.1rem; line-height: 1; }
[class*="st-key-th_composer"] [data-testid="stFormSubmitButton"] > button p { font-size: 1.1rem; margin: 0; line-height: 1; }
[class*="st-key-th_composer"] [data-testid="stBaseButton-secondaryFormSubmit"] { background: var(--accent-soft) !important;
  border-color: transparent !important; }

/* side panel */
.st-key-th_sidepanel [data-testid="stTabs"] [role="tab"] { font-weight: 500; }
.st-key-th_sidepanel [data-testid="stTabs"] [aria-selected="true"] { color: var(--accent); }

/* no "Press Enter to submit/apply" hints: people know Enter sends */
[data-testid="InputInstructions"] { display: none !important; }

/* theme switch: one round button, moon in light mode, sun in dark mode */
.st-key-th_theme { display: flex; justify-content: flex-end; }
.st-key-theme_btn button { width: 44px; height: 44px; min-height: 44px; padding: 0 !important; border-radius: 50% !important;
  background: var(--surface) !important; border: 1px solid var(--border) !important; box-shadow: var(--shadow-sm);
  font-size: 1.25rem; line-height: 1; transition: transform .25s var(--ease), box-shadow .15s var(--ease), border-color .15s var(--ease); }
.st-key-theme_btn button:hover { transform: rotate(-18deg) scale(1.06); border-color: var(--accent) !important;
  box-shadow: var(--shadow); background: var(--accent-soft) !important; }
.st-key-theme_btn button p { font-size: 1.25rem; margin: 0; }

/* hover hints follow the theme (Streamlit's own tooltip is always white, unreadable in dark mode) */
[data-baseweb="tooltip"], [data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"] {
  background: var(--surface) !important; color: var(--text) !important; border-radius: var(--r-sm) !important; }
[data-baseweb="tooltip"] { border: 1px solid var(--border) !important; box-shadow: var(--shadow) !important; }
[data-testid="stTooltipContent"] * { color: var(--text) !important; }

/* the theme button stays in the top-right corner at every width (no row of its own on phones) */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-th_theme) { flex-wrap: nowrap !important; }
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-th_theme) > [data-testid="stColumn"]:first-child {
  flex: 1 1 auto !important; min-width: 0 !important; width: auto !important; }
[data-testid="stColumn"]:has(.st-key-th_theme) { flex: 0 0 48px !important; min-width: 48px !important; width: 48px !important; }

/* side panel: the follow-up bar sits at the bottom of the panel */
.st-key-th_composer_followup { padding: .3rem 0 .6rem !important; }

/* responsive: tablet and phone */
@media (max-width: 1024px) { .block-container { padding-left: 1.2rem; padding-right: 1.2rem; } .th-hero h1 { font-size: 1.8rem; } }
@media (max-width: 640px) {
  .block-container { padding-left: .75rem; padding-right: .75rem; padding-top: 1rem; }
  .th-hero h1 { font-size: 1.5rem; }
  .th-q-bubble { max-width: 92%; }
  .th-avatar-user { display: none; }
}
"""


def build_css(mode: str) -> str:
    """Return the full <style> block for ``mode`` (``light`` or ``dark``)."""
    palette = PALETTES.get(mode, PALETTES[LIGHT])
    variables = "\n".join(f"  --{name}: {value};" for name, value in palette.items())
    body = _BASE_CSS.replace("__FONTS__", FONTS_URL).replace("__SCHEME__", "dark" if mode == DARK else "light")
    return f"<style>\n:root {{\n{variables}\n}}\n{body}\n</style>"

PANEL_CSS = """<style>
/* workspace: use the whole width (chat left, side panel right) instead of a narrow centred column */
.block-container, [data-testid='stBottomBlockContainer'] { max-width: 100% !important; padding-left: 2rem !important;
  padding-right: 2rem !important; }
@media (max-width: 640px) { .block-container { padding-left: .75rem !important; padding-right: .75rem !important; } }
/* the side panel column stays on screen while the chat scrolls */
[data-testid="stColumn"]:has(.st-key-th_sidepanel) { position: sticky; top: 4.4rem; align-self: flex-start;
  max-height: calc(100vh - 5.2rem); overflow-y: auto; scroll-padding-top: .5rem; }
</style>"""
