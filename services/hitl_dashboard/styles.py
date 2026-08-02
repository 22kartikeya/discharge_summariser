"""Visual system — clinical slate + seafoam with high-contrast type."""

from __future__ import annotations

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:opsz,wght@9..144,550;9..144,650;9..144,700&display=swap');

:root {
  --ink: #0b1520;
  --ink-soft: #334552;
  --ink-mute: #5a6d79;
  --paper: #f2f5f3;
  --paper-2: #e6ece8;
  --sea: #0b6f64;
  --sea-deep: #084f48;
  --sea-glow: rgba(11, 111, 100, 0.14);
  --alert: #9f1d14;
  --warn: #9a3b06;
  --ok: #05603a;
  --line: rgba(11, 21, 32, 0.12);
  --shadow: 0 14px 40px rgba(11, 21, 32, 0.08);
  --sidebar-ink: #f4f8f6;
  --sidebar-mute: rgba(244, 248, 246, 0.72);
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: "DM Sans", "Segoe UI", sans-serif !important;
  color: var(--ink) !important;
}

.stApp {
  background:
    radial-gradient(1100px 520px at 8% -8%, rgba(11,111,100,0.18), transparent 58%),
    radial-gradient(800px 420px at 96% 4%, rgba(11,21,32,0.07), transparent 52%),
    linear-gradient(180deg, #f8faf9 0%, #eef3f0 48%, #e7eeea 100%);
}

/* ---- Main canvas type: force readable contrast (fixes washed headings) ---- */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
.page-title, .panel-title, .brand-title {
  font-family: "Fraunces", Georgia, "Times New Roman", serif !important;
  letter-spacing: -0.025em !important;
  color: var(--ink) !important;
  opacity: 1 !important;
  -webkit-text-fill-color: var(--ink) !important;
}

[data-testid="stAppViewContainer"] h1,
[data-testid="stMarkdownContainer"] h1,
.page-title {
  font-size: 2rem !important;
  font-weight: 700 !important;
  line-height: 1.15 !important;
  margin: 0 0 0.35rem 0 !important;
}

[data-testid="stAppViewContainer"] h2,
[data-testid="stMarkdownContainer"] h2 {
  font-size: 1.55rem !important;
  font-weight: 650 !important;
  line-height: 1.2 !important;
  margin: 0.2rem 0 0.45rem 0 !important;
}

[data-testid="stAppViewContainer"] h3,
[data-testid="stMarkdownContainer"] h3,
.panel-title {
  font-size: 1.15rem !important;
  font-weight: 650 !important;
  color: var(--ink) !important;
}

[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] span,
[data-testid="stMarkdownContainer"] p {
  color: var(--ink) !important;
  opacity: 1 !important;
}

[data-testid="stAppViewContainer"] .stCaption,
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"],
.page-lede {
  color: var(--ink-soft) !important;
  -webkit-text-fill-color: var(--ink-soft) !important;
  opacity: 1 !important;
  font-size: 0.98rem !important;
  line-height: 1.45 !important;
}

/* ---- Sidebar (scoped — do not paint * everything light) ---- */
section[data-testid="stSidebar"] {
  background: linear-gradient(185deg, #0b1520 0%, #123039 58%, #0f2a30 100%);
  border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] > div {
  background: transparent;
}
section[data-testid="stSidebar"] .brand-lockup,
section[data-testid="stSidebar"] .brand-kicker,
section[data-testid="stSidebar"] .brand-title,
section[data-testid="stSidebar"] .brand-sub,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: var(--sidebar-ink) !important;
  -webkit-text-fill-color: var(--sidebar-ink) !important;
}
section[data-testid="stSidebar"] .brand-title {
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  font-size: 1.65rem !important;
  font-weight: 700 !important;
}
section[data-testid="stSidebar"] .brand-kicker {
  color: #7dcdb8 !important;
  -webkit-text-fill-color: #7dcdb8 !important;
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.16em;
  margin-bottom: 0.4rem;
  font-family: "DM Sans", sans-serif !important;
}
section[data-testid="stSidebar"] .brand-sub {
  color: var(--sidebar-mute) !important;
  -webkit-text-fill-color: var(--sidebar-mute) !important;
  font-size: 0.86rem;
  margin-top: 0.4rem;
  font-family: "DM Sans", sans-serif !important;
}
section[data-testid="stSidebar"] .stRadio label {
  padding: 0.6rem 0.8rem !important;
  border-radius: 10px;
  border: 1px solid transparent;
  transition: background 160ms ease, border-color 160ms ease, transform 160ms ease;
}
section[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(255,255,255,0.07);
  transform: translateX(2px);
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
  background: rgba(255,255,255,0.08) !important;
  color: #f4f8f6 !important;
  border-color: rgba(255,255,255,0.16) !important;
}
section[data-testid="stSidebar"] hr {
  border-color: rgba(255,255,255,0.12) !important;
}

.brand-lockup {
  padding: 0.35rem 0 1.15rem 0;
  border-bottom: 1px solid rgba(255,255,255,0.1);
  margin-bottom: 1rem;
  animation: rise 480ms ease both;
}

/* ---- Page header band ---- */
.page-header {
  margin: 0.15rem 0 1.15rem 0;
  padding: 1rem 1.15rem 1.05rem;
  border-radius: 16px;
  background: linear-gradient(135deg, rgba(255,255,255,0.92), rgba(236,244,240,0.88));
  border: 1px solid var(--line);
  border-left: 5px solid var(--sea);
  box-shadow: var(--shadow);
  animation: rise 420ms ease both;
}
.page-header .page-title {
  margin: 0 !important;
}
.page-header .page-lede {
  margin: 0.35rem 0 0 0 !important;
  max-width: 46rem;
}

.hero-strip {
  display: flex;
  gap: 0.85rem;
  align-items: stretch;
  flex-wrap: wrap;
  margin: 0 0 1rem 0;
  animation: rise 500ms ease both;
}
.stat-tile {
  flex: 1 1 150px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.95rem 1.05rem;
  box-shadow: var(--shadow);
  transition: transform 180ms ease, box-shadow 180ms ease;
}
.stat-tile:hover {
  transform: translateY(-2px);
  box-shadow: 0 18px 44px rgba(11, 21, 32, 0.12);
}
.stat-label {
  font-family: "DM Sans", sans-serif;
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: var(--ink-mute) !important;
  -webkit-text-fill-color: var(--ink-mute) !important;
  margin-bottom: 0.4rem;
  font-weight: 600;
}
.stat-value {
  font-family: "Fraunces", Georgia, serif;
  font-size: 1.4rem;
  font-weight: 700;
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
.stat-value.ok { color: var(--ok) !important; -webkit-text-fill-color: var(--ok) !important; }
.stat-value.warn { color: var(--warn) !important; -webkit-text-fill-color: var(--warn) !important; }
.stat-value.bad { color: var(--alert) !important; -webkit-text-fill-color: var(--alert) !important; }
.stat-value.sea { color: var(--sea-deep) !important; -webkit-text-fill-color: var(--sea-deep) !important; }

.panel {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1.1rem 1.2rem 1.2rem;
  box-shadow: var(--shadow);
  margin-bottom: 1rem;
  animation: rise 560ms ease both;
}
.panel h3, .panel .panel-title {
  margin-top: 0 !important;
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
.panel p {
  color: var(--ink-soft) !important;
  -webkit-text-fill-color: var(--ink-soft) !important;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem 0.7rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
}
.badge-sea {
  background: var(--sea-glow);
  color: var(--sea-deep) !important;
  -webkit-text-fill-color: var(--sea-deep) !important;
  border-color: rgba(11,111,100,0.25);
}
.badge-ok {
  background: rgba(5,96,58,0.12);
  color: var(--ok) !important;
  -webkit-text-fill-color: var(--ok) !important;
  border-color: rgba(5,96,58,0.22);
}
.badge-warn {
  background: rgba(154,59,6,0.12);
  color: var(--warn) !important;
  -webkit-text-fill-color: var(--warn) !important;
  border-color: rgba(154,59,6,0.22);
}
.badge-bad {
  background: rgba(159,29,20,0.12);
  color: var(--alert) !important;
  -webkit-text-fill-color: var(--alert) !important;
  border-color: rgba(159,29,20,0.22);
}
.badge-mute {
  background: rgba(11,21,32,0.06);
  color: var(--ink-soft) !important;
  -webkit-text-fill-color: var(--ink-soft) !important;
}

.finding {
  border-left: 4px solid var(--sea);
  padding: 0.75rem 0.95rem;
  margin: 0.5rem 0;
  background: #ffffff;
  border: 1px solid var(--line);
  border-left-width: 4px;
  border-radius: 0 12px 12px 0;
  color: var(--ink) !important;
}
.finding strong {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
.finding.critical { border-left-color: var(--alert); background: #fff7f6; }
.finding.warning { border-left-color: var(--warn); background: #fff8f1; }

.doc-preview {
  font-family: "DM Sans", ui-monospace, monospace;
  white-space: pre-wrap;
  background: #0b1520;
  color: #e2efe8 !important;
  -webkit-text-fill-color: #e2efe8 !important;
  border-radius: 14px;
  padding: 1.05rem 1.15rem;
  max-height: 420px;
  overflow: auto;
  font-size: 0.9rem;
  line-height: 1.55;
  border: 1px solid rgba(255,255,255,0.08);
}

.pipeline-rail {
  display: flex;
  gap: 0.4rem;
  flex-wrap: wrap;
  margin: 0.35rem 0 1.1rem;
}
.pipeline-step {
  font-size: 0.72rem;
  padding: 0.32rem 0.58rem;
  border-radius: 8px;
  background: rgba(11,21,32,0.06);
  color: var(--ink-soft) !important;
  -webkit-text-fill-color: var(--ink-soft) !important;
  border: 1px solid var(--line);
  font-weight: 600;
}
.pipeline-step.done {
  background: var(--sea-glow);
  color: var(--sea-deep) !important;
  -webkit-text-fill-color: var(--sea-deep) !important;
  border-color: rgba(11,111,100,0.28);
}

/* Primary actions */
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
div[data-testid="stButton"] > button {
  background: linear-gradient(180deg, var(--sea) 0%, var(--sea-deep) 100%) !important;
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  border: 1px solid rgba(0,0,0,0.08) !important;
  border-radius: 11px !important;
  font-weight: 700 !important;
  padding: 0.55rem 1rem !important;
  box-shadow: 0 8px 18px rgba(8, 79, 72, 0.22);
  transition: transform 150ms ease, filter 150ms ease !important;
}
.stButton > button:hover {
  transform: translateY(-1px);
  filter: brightness(1.06);
}

/* Inputs on main canvas */
[data-testid="stAppViewContainer"] label {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  font-weight: 600 !important;
}
[data-testid="stAppViewContainer"] .stTextInput input,
[data-testid="stAppViewContainer"] .stTextArea textarea,
[data-testid="stAppViewContainer"] [data-baseweb="select"] > div {
  background: #ffffff !important;
  color: var(--ink) !important;
  border-color: rgba(11,21,32,0.18) !important;
}

div[data-testid="stExpander"] {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 14px;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary span {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  font-weight: 700 !important;
}

div[data-testid="stTabs"] button {
  color: var(--ink-soft) !important;
  font-weight: 600 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--sea-deep) !important;
  -webkit-text-fill-color: var(--sea-deep) !important;
}

@keyframes rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

@media (max-width: 768px) {
  [data-testid="stAppViewContainer"] h1,
  .page-title { font-size: 1.55rem !important; }
  .stat-tile { flex: 1 1 100%; }
}
"""


def page_header_html(title: str, lede: str) -> str:
    """High-contrast page title band (avoids washed Streamlit markdown headings)."""
    return (
        f'<div class="page-header">'
        f'<div class="page-title">{title}</div>'
        f'<p class="page-lede">{lede}</p>'
        f"</div>"
    )


def inject_styles() -> None:
    import streamlit as st

    st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)
