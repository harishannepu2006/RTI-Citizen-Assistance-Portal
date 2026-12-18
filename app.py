import html
import math
import os
from pathlib import Path
import re
from typing import List, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import CrossEncoder
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="RTI Mitra | RTI Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
# Your key file is named ".rtienv" because ".env" is the virtual-environment folder.
ENV_DIAGNOSTIC: List[str] = []


def _load_key_file(path: Path) -> None:
    """Read KEY=VALUE lines (handles UTF-8/UTF-16/BOM, quotes, spaces) and export them."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8-sig", errors="ignore")

    found_vars = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        name, _, value = line.partition("=")
        name = name.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if name and value:
            os.environ[name] = value  # override empty/stale values
            found_vars.append(name)

    ENV_DIAGNOSTIC.append(
        f"{path.name}: {len(raw)} bytes, variables found: {', '.join(found_vars) or 'none'}"
    )


for _env_name in (".rtienv", ".env"):
    _env_file = BASE_DIR / _env_name
    if _env_file.is_file():
        _load_key_file(_env_file)
    else:
        ENV_DIAGNOSTIC.append(f"{_env_name}: not a file in {BASE_DIR}")

# Auto-detect whether RTI_qdrant.db is placed inside Data/ or project root
if (BASE_DIR / "Data" / "RTI_qdrant.db").exists():
    QDRANT_PATH = BASE_DIR / "Data" / "RTI_qdrant.db"
else:
    QDRANT_PATH = BASE_DIR / "RTI_qdrant.db"

IMAGE_PATH = BASE_DIR / "assets" / "rti_banner.png"
COLLECTION_NAME = "rti_act_hybrid"


# ==================================================
# 2. CUSTOM CSS  (INDIAN JUDICIAL ELEGANCE THEME)
# ==================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --navy: #14213D;
    --maroon: #800020;
    --gold: #C5A059;
    --ivory: #FAF7F0;
    --surface: #FFFFFF;
    --ink: #252525;
    --saffron: #D98A32;
    --green: #2E6B4F;
    --muted: #5B5F69;
    --line: #E8E0CC;
    --serif: 'Playfair Display', Georgia, 'Times New Roman', serif;
    --sans: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--ivory);
    color: var(--ink);
    font-family: var(--sans);
}

/* Hide visible scrollbars while keeping normal scrolling enabled. */
html, body, *, *::before, *::after {
    scrollbar-width: none !important;
    -ms-overflow-style: none !important;
}
*::-webkit-scrollbar {
    width: 0 !important;
    height: 0 !important;
    display: none !important;
}
.stApp p, .stApp li, .stApp label { font-family: var(--sans); }
[data-testid="stIconMaterial"], .material-icons, [class*="material-symbols"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}
.stApp h1, .stApp h2, .stApp h3 { font-family: var(--serif); color: var(--navy); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1180px; }
.stApp, .block-container { overflow-x: hidden; }

/* ---------- Hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #14213D 0%, #1C2E55 58%, #3A1A2A 100%);
    border-bottom: 3px solid var(--gold);
    border-radius: 18px;
    padding: 34px 36px 28px 36px;
    margin-bottom: 18px;
    color: #FAF7F0;
    animation: fadeIn .6s ease-out both;
}
.hero-chakra { position: absolute; right: -30px; top: -30px; width: 230px; height: 230px; opacity: .22; pointer-events: none; }
.hero-title { font-family: var(--serif); font-size: 46px; font-weight: 800; margin: 0; color: #FAF7F0; line-height: 1.15; }
.hero-sub { font-family: var(--serif); font-size: 21px; color: var(--gold); margin: 6px 0 10px 0; }
.hero-tag { font-size: 15px; color: #E9E3D3; max-width: 620px; line-height: 1.6; margin-bottom: 16px; }
.badge {
    display: inline-block; padding: 5px 13px; margin: 0 8px 8px 0; border-radius: 999px;
    background: rgba(250,247,240,.10); border: 1px solid rgba(197,160,89,.65);
    color: #FAF7F0; font-size: 13px; font-weight: 500;
}
.hero-note { font-size: 12px; color: #C9C3B2; margin-top: 4px; }

/* ---------- Section headings ---------- */
.sec-head { margin: 6px 0 14px 0; }
.sec-head h2 { font-family: var(--serif); color: var(--navy); font-size: 28px; margin: 0; }
.sec-head p { color: var(--muted); margin: 4px 0 0 0; font-size: 15px; }
.sec-rule { height: 2px; width: 64px; background: var(--gold); border-radius: 2px; margin-top: 10px; }

/* ---------- Navigation (horizontal radios styled as pills) ---------- */
div[data-testid="stRadio"] div[role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 999px;
    padding: 8px 16px; margin: 0; cursor: pointer; min-height: 40px;
    transition: background-color .2s ease, border-color .2s ease, box-shadow .2s ease;
}
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child { display: none; }
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { border-color: var(--gold); box-shadow: 0 2px 8px rgba(20,33,61,.10); }
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: var(--navy); border-color: var(--navy); box-shadow: 0 3px 10px rgba(20,33,61,.25);
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) * { color: #FAF7F0 !important; }
div[data-testid="stRadio"] label[data-baseweb="radio"] p { font-weight: 600; font-size: 14px; }

/* ---------- Buttons & inputs ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 12px; font-weight: 600; min-height: 44px;
    border: 1px solid var(--navy); color: var(--navy); background: var(--surface);
    transition: background-color .2s ease, color .2s ease, box-shadow .2s ease, transform .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--navy); color: #FAF7F0; border-color: var(--navy);
    box-shadow: 0 4px 12px rgba(20,33,61,.22); transform: translateY(-1px);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
div[data-testid="stRadio"] label:focus-within { outline: 2px solid var(--gold); outline-offset: 2px; }
div[data-testid="stTextInput"] input, div[data-baseweb="select"] > div { border-radius: 10px; }

/* ---------- Cards ---------- */
.prompt-card, .k-card {
    background: var(--surface); border: 1px solid var(--line); border-top: 3px solid var(--gold);
    border-radius: 14px; padding: 16px 18px; box-shadow: 0 2px 10px rgba(20,33,61,.07);
    transition: box-shadow .25s ease, transform .25s ease, border-color .25s ease;
}
.prompt-card { min-height: 128px; margin-bottom: 6px; }
.k-card { min-height: 215px; margin-bottom: 6px; }
.prompt-card:hover, .k-card:hover { box-shadow: 0 8px 22px rgba(20,33,61,.15); transform: translateY(-2px); border-color: var(--gold); }
.pc-head { display: flex; align-items: center; gap: 10px; }
.pc-icon { font-size: 24px; }
.pc-title { font-family: var(--serif); font-weight: 700; color: var(--navy); font-size: 17px; }
.pc-desc { color: var(--muted); font-size: 13.5px; margin-top: 8px; line-height: 1.55; }
.k-card .pc-title { font-size: 19px; }
.k-points { margin: 10px 0 0 0; padding-left: 18px; color: var(--ink); font-size: 14px; line-height: 1.7; }
.k-card.navy { border-top-color: var(--navy); }
.k-card.maroon { border-top-color: var(--maroon); }
.k-card.saffron { border-top-color: var(--saffron); }
.k-card.green { border-top-color: var(--green); }

/* ---------- Chat ---------- */
.user-row { display: flex; justify-content: flex-end; margin: 10px 0; }
.user-bubble {
    background: var(--navy); color: #FAF7F0; padding: 12px 18px; border-radius: 18px 18px 4px 18px;
    max-width: 82%; font-size: 15px; line-height: 1.6; white-space: pre-wrap; overflow-wrap: anywhere;
    box-shadow: 0 2px 8px rgba(20,33,61,.18);
}
.user-tag { text-align: right; font-size: 12px; color: var(--muted); margin-bottom: 2px; }
[data-testid="stChatMessage"] {
    background: var(--surface); border: 1px solid var(--line); border-left: 3px solid var(--gold);
    border-radius: 14px; padding: 14px 18px; box-shadow: 0 2px 10px rgba(20,33,61,.06);
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { font-size: 15px; line-height: 1.7; color: var(--ink); }
[data-testid="stChatInput"] { border-radius: 999px; border: 1px solid var(--gold); background: var(--surface); }
.ai-label { font-family: var(--serif); font-weight: 700; color: var(--navy); font-size: 14px; margin-bottom: 6px; }
.mapping-box {
    background: #FBF3E4; border-left: 4px solid var(--saffron); padding: 10px 14px; border-radius: 8px;
    margin-bottom: 8px; font-size: 14px; color: var(--ink);
}
.passage {
    background: #FDFBF6; border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px;
    font-size: 14px; line-height: 1.7; white-space: pre-wrap; overflow-wrap: anywhere; margin: 6px 0 10px 0;
}
.passage-meta { font-size: 12.5px; color: var(--muted); margin-bottom: 4px; }

/* ---------- Empty state ---------- */
.empty {
    text-align: center; padding: 26px 16px 10px 16px; background: var(--surface);
    border: 1px dashed var(--gold); border-radius: 16px; margin-bottom: 16px;
}
.empty-ring {
    width: 74px; height: 74px; margin: 0 auto 10px auto; border-radius: 50%;
    background: radial-gradient(circle, #FBF3E4 0%, #F1E6CB 100%);
    border: 2px solid var(--gold); display: flex; align-items: center; justify-content: center; font-size: 34px;
}
.empty h3 { margin: 4px 0; font-size: 22px; }
.empty p { color: var(--muted); max-width: 560px; margin: 4px auto 10px auto; font-size: 14.5px; }

/* ---------- Reference cards (lookup) ---------- */
.ref-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 16px 20px; margin: 8px 0 12px 0; box-shadow: 0 2px 10px rgba(20,33,61,.07); }
.ref-card.act { border-left: 5px solid var(--navy); }
.ref-card.rule { border-left: 5px solid var(--maroon); }
.ref-tag { display: inline-block; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; color: #fff; }
.ref-card.act .ref-tag { background: var(--navy); }
.ref-card.rule .ref-tag { background: var(--maroon); }
.ref-title { font-family: var(--serif); font-size: 24px; font-weight: 700; color: var(--navy); margin: 8px 0 4px 0; }
.ref-sum { color: var(--ink); font-size: 15px; line-height: 1.65; }

/* ---------- Pipeline ---------- */
.pipe { display: flex; flex-direction: column; margin: 6px 0; }
.pipe-stage { position: relative; display: flex; gap: 12px; padding: 7px 0; }
.pipe-stage:not(:last-child)::after {
    content: ""; position: absolute; left: 17px; top: 44px; bottom: -7px; width: 2px;
    background: linear-gradient(var(--gold), rgba(197,160,89,.25));
}
.pipe-ico {
    flex: 0 0 36px; width: 36px; height: 36px; border-radius: 50%; background: var(--navy);
    border: 2px solid var(--gold); display: flex; align-items: center; justify-content: center; font-size: 16px;
}
.pipe-body { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 7px 12px; flex: 1; min-width: 0; }
.pipe-label { font-weight: 700; color: var(--navy); font-size: 13.5px; }
.pipe-val { color: var(--ink); font-size: 13.5px; overflow-wrap: anywhere; }


/* ---------- Expanders ---------- */
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }

/* ---------- Footer ---------- */
.footer { margin-top: 34px; padding-top: 18px; border-top: 1px solid var(--gold); text-align: center; color: var(--muted); font-size: 13px; line-height: 1.7; }
.footer-brand { font-family: var(--serif); font-size: 18px; font-weight: 700; color: var(--navy); }
.footer-disc { max-width: 640px; margin: 10px auto 0 auto; font-size: 12px; color: #6E7280; }

@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

@media (max-width: 768px) {
    .hero { padding: 24px 20px 20px 20px; }
    .hero-title { font-size: 34px; }
    .hero-sub { font-size: 17px; }
    .hero-chakra { width: 150px; height: 150px; right: -40px; top: -40px; }
    .user-bubble { max-width: 94%; }
    .k-card, .prompt-card { min-height: 0; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
    .prompt-card:hover, .k-card:hover, .stButton > button:hover { transform: none !important; }
}

/* ==================================================
   RTI MITRA — FULL-WIDTH RESPONSIVE REDESIGN
   ================================================== */
:root {
    --navy: #102344;
    --maroon: #76263b;
    --gold: #c9a45c;
    --ivory: #fbf9f3;
    --surface: #ffffff;
    --ink: #202938;
    --muted: #657084;
    --line: #e7e1d4;
}

/* Use the available browser width instead of a narrow centered column. */
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.block-container {
    width: 100% !important;
    max-width: 100% !important;
}
.block-container {
    padding-top: clamp(1rem, 2.5vw, 2.2rem) !important;
    padding-bottom: 5rem !important;
    padding-left: clamp(1rem, 3.2vw, 3.75rem) !important;
    padding-right: clamp(1rem, 3.2vw, 3.75rem) !important;
    margin: 0 auto !important;
}

/* Larger, cleaner hero banner. */
.hero {
    width: 100%;
    box-sizing: border-box;
    padding: clamp(1.7rem, 3.5vw, 3.4rem) clamp(1.4rem, 3vw, 3rem);
    border-radius: 22px;
    margin-bottom: 1.35rem;
    box-shadow: 0 12px 32px rgba(16, 35, 68, .12);
}
.hero-title { font-size: clamp(2.25rem, 4vw, 3.5rem); }
.hero-sub { font-size: clamp(1.05rem, 1.8vw, 1.45rem); }
.hero-tag { max-width: 900px; font-size: clamp(.95rem, 1.2vw, 1.08rem); }

/* Navigation stretches across the page and wraps cleanly on smaller screens. */
div[data-testid="stRadio"] { width: 100%; }
div[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex;
    width: 100%;
    gap: .65rem;
    padding: .35rem 0 1.1rem;
}
div[data-testid="stRadio"] label[data-baseweb="radio"] {
    flex: 0 1 auto;
    min-height: 44px;
    padding: .65rem 1.15rem;
    background: #fff;
    box-shadow: 0 2px 8px rgba(16, 35, 68, .04);
}

/* Page sections and content cards use the full available width. */
.sec-head { margin: 1.1rem 0 1.25rem; }
.sec-head h2 { font-size: clamp(1.6rem, 2.3vw, 2.15rem); }
.sec-head p { max-width: 1100px; }
.prompt-card, .k-card, .ref-card, [data-testid="stChatMessage"] {
    box-sizing: border-box;
    width: 100%;
}
.prompt-card, .k-card {
    padding: 1.25rem 1.4rem;
    border-radius: 16px;
}
.prompt-card { min-height: 145px; }
.k-card { min-height: 205px; }

/* Chat transcript and composer expand with the page. */
[data-testid="stChatMessage"] {
    max-width: 100% !important;
    padding: 1.1rem 1.35rem;
    margin: .75rem 0;
}
[data-testid="stChatInput"] {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box;
    border-radius: 16px !important;
    box-shadow: 0 5px 20px rgba(16, 35, 68, .08);
}
[data-testid="stChatInput"] > div { width: 100% !important; }
.user-bubble { max-width: min(78%, 1100px); }

/* Consistent controls and comfortable reading width. */
.stButton > button, .stDownloadButton > button { min-height: 46px; }
[data-testid="stExpander"] { margin: .55rem 0; }
.stMarkdown, [data-testid="stMarkdownContainer"] { overflow-wrap: anywhere; }
.footer { width: 100%; box-sizing: border-box; }

@media (min-width: 1500px) {
    .hero { padding-top: 3.5rem; padding-bottom: 3rem; }
    .sec-head { margin-top: 1.5rem; }
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { font-size: 1.02rem; }
}
@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] { gap: .45rem; }
    div[data-testid="stRadio"] label[data-baseweb="radio"] { padding: .55rem .8rem; }
    .user-bubble { max-width: 94%; }
}
@media (max-width: 600px) {
    .hero { border-radius: 15px; padding: 1.5rem 1.1rem; }
    .hero-title { font-size: 2rem; }
    .hero-chakra { opacity: .12; }
    div[data-testid="stRadio"] div[role="radiogroup"] { flex-direction: column; align-items: stretch; }
    div[data-testid="stRadio"] label[data-baseweb="radio"] { width: 100%; }
    .prompt-card, .k-card { min-height: 0; }
}

/* ---------- DISTINCTIVE RTI MITRA VISUAL IDENTITY ---------- */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
    --navy: #123C3A;
    --maroon: #B65345;
    --gold: #D5A45B;
    --ivory: #F1F7F4;
    --surface: #FFFFFF;
    --ink: #172D2B;
    --saffron: #E07A5F;
    --green: #287A67;
    --muted: #617773;
    --line: #D8E7E0;
    --serif: 'Manrope', 'Segoe UI', sans-serif;
    --sans: 'DM Sans', 'Segoe UI', system-ui, sans-serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 8% 0%, #E2F0E9 0%, transparent 36%),
                linear-gradient(180deg, #F5F9F6 0%, #EDF4F0 100%) !important;
    color: var(--ink) !important;
}
.stApp h1, .stApp h2, .stApp h3 { color: var(--navy) !important; }
.hero {
    background: linear-gradient(118deg, #103D3A 0%, #17665D 58%, #253F52 100%) !important;
    border: 1px solid rgba(213,164,91,.55) !important;
    border-bottom: 5px solid #E07A5F !important;
    border-radius: 26px !important;
    box-shadow: 0 18px 42px rgba(18,60,58,.17) !important;
}
.hero-title { color: #F5FBF7 !important; letter-spacing: -1.5px; }
.hero-sub { color: #F0C98B !important; }
.hero-tag { color: #E0F0E9 !important; }
.hero-note { color: #BFD8CF !important; }
.badge {
    background: rgba(232,247,239,.12) !important;
    border: 1px solid rgba(213,164,91,.72) !important;
    color: #F7FBF8 !important;
    backdrop-filter: blur(8px);
}
.sec-head h2, .pc-title, .ref-title, .ai-label, .footer-brand { color: #123C3A !important; }
.sec-rule { background: linear-gradient(90deg, #E07A5F, #D5A45B) !important; height: 3px !important; }
div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: #FFFFFF !important;
    border: 1px solid #D2E4DC !important;
    border-radius: 12px !important;
    box-shadow: 0 3px 12px rgba(18,60,58,.05) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    border-color: #E07A5F !important;
    box-shadow: 0 5px 15px rgba(224,122,95,.12) !important;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: #17665D !important;
    border-color: #17665D !important;
    box-shadow: 0 5px 16px rgba(23,102,93,.2) !important;
}
.stButton > button, .stDownloadButton > button {
    color: #17665D !important;
    border: 1px solid #B8D3C8 !important;
    background: #FFFFFF !important;
    border-radius: 12px !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    color: #FFFFFF !important;
    background: #17665D !important;
    border-color: #17665D !important;
    box-shadow: 0 7px 18px rgba(23,102,93,.18) !important;
}
.prompt-card, .k-card, .ref-card, [data-testid="stChatMessage"], [data-testid="stExpander"] {
    background: rgba(255,255,255,.94) !important;
    border-color: #D8E7E0 !important;
    box-shadow: 0 7px 22px rgba(18,60,58,.055) !important;
    border-radius: 17px !important;
}
.prompt-card, .k-card { border-top: 4px solid #E07A5F !important; }
.prompt-card:hover, .k-card:hover {
    border-color: #E07A5F !important;
    box-shadow: 0 12px 26px rgba(18,60,58,.11) !important;
}
.k-card.navy { border-top-color: #17665D !important; }
.k-card.maroon { border-top-color: #B65345 !important; }
.k-card.saffron { border-top-color: #D5A45B !important; }
.k-card.green { border-top-color: #83A95B !important; }
.user-bubble {
    background: linear-gradient(135deg, #17665D, #123C3A) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(18,60,58,.16) !important;
}
[data-testid="stChatMessage"] { border-left: 4px solid #E07A5F !important; }
[data-testid="stChatInput"] {
    border: 1.5px solid #B8D3C8 !important;
    background: #FFFFFF !important;
    box-shadow: 0 8px 24px rgba(18,60,58,.09) !important;
}
.mapping-box { background: #FFF3E9 !important; border-left-color: #E07A5F !important; }
.passage { background: #F5FAF7 !important; border-color: #D8E7E0 !important; }
.empty { background: #FFFFFF !important; border-color: #D5A45B !important; }
.empty-ring { background: radial-gradient(circle, #E8F4ED 0%, #D7EAE0 100%) !important; border-color: #83A95B !important; }
.ref-card.act { border-left-color: #17665D !important; }
.ref-card.rule { border-left-color: #B65345 !important; }
.ref-card.act .ref-tag { background: #17665D !important; }
.ref-card.rule .ref-tag { background: #B65345 !important; }
.pipe-ico { background: #17665D !important; border-color: #D5A45B !important; }
.pipe-stage:not(:last-child)::after { background: linear-gradient(#D5A45B, rgba(213,164,91,.2)) !important; }
.footer { border-top-color: #D5A45B !important; }

</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# 3. HERO SECTION
# ==================================================

def chakra_svg() -> str:
    """Subtle Ashoka Chakra-inspired decorative wheel (24 spokes)."""
    spokes = "".join(
        f'<line x1="50" y1="50" x2="{50 + 38 * math.cos(math.radians(i * 15)):.2f}" '
        f'y2="{50 + 38 * math.sin(math.radians(i * 15)):.2f}"/>'
        for i in range(24)
    )
    return (
        '<svg class="hero-chakra" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" '
        'aria-hidden="true" fill="none" stroke="#E07A5F" stroke-width="1.6">'
        '<circle cx="50" cy="50" r="44"/><circle cx="50" cy="50" r="38"/>'
        f'<circle cx="50" cy="50" r="6" fill="#E07A5F"/>{spokes}</svg>'
    )


st.markdown(
    '<div class="hero">'
    + chakra_svg()
    + '<div class="hero-title">⚖️ RTI Mitra</div>'
    '<div class="hero-sub">Your Intelligent Right to Information Assistant</div>'
    '<div class="hero-tag">Empowering Citizens Through Knowledge, Transparency and the Right to Information.</div>'
    '<div><span class="badge">📜 RTI Act, 2005</span>'
    '<span class="badge">🏛️ RTI Rules, 2012</span>'
    '<span class="badge">🤖 AI-Powered Legal Research</span></div>'
    '<div class="hero-note">An independent educational project. Not an official Government of India service.</div>'
    "</div>",
    unsafe_allow_html=True,
)


# ==================================================
# 4. SESSION STATE
# ==================================================

NAV_CHAT = "💬 Ask RTI Mitra"
NAV_LAWS = "📚 Explore RTI Laws"
NAV_LOOKUP = "🔎 Section & Rule Explorer"
NAV_ABOUT = "🏛️ About RTI"
NAV_ITEMS = [NAV_CHAT, NAV_LAWS, NAV_LOOKUP, NAV_ABOUT]

SETTING_DEFAULTS = {
    "act_filter": "Auto-detect",
    "use_rewrite": True,
    "fetch_k": 20,
    "rerank_n": 10,
    "final_k": 5,
    "lambda_mult": 0.6,
    "show_sources": True,
}

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "nav" not in st.session_state:
    st.session_state.nav = NAV_CHAT

for _k, _v in SETTING_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if "lookup_item" not in st.session_state:
    st.session_state.lookup_item = "Section 3"
if "lookup_search" not in st.session_state:
    st.session_state.lookup_search = ""
if "lookup_type" not in st.session_state:
    st.session_state.lookup_type = "All"
if "lookup_cache" not in st.session_state:
    st.session_state.lookup_cache = {}


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None


def ask_question(question: str):
    """Callback used by suggestion cards: queue the question and open the chat."""
    st.session_state.pending_question = question
    st.session_state.nav = NAV_CHAT


def open_lookup(item: str):
    """Callback used by knowledge cards: open an item in the Section & Rule Explorer."""
    st.session_state.nav = NAV_LOOKUP
    st.session_state.lookup_item = item
    st.session_state.lookup_search = ""
    st.session_state.lookup_type = "All"


def pill(ok: bool, text: str) -> str:
    return f'<span class="pill {"ok" if ok else "bad"}">{html.escape(text)}</span>'


# ==================================================
# 5. APPLICATION CONFIGURATION (NO SIDEBAR)
# ==================================================

# Keep retrieval settings fixed for a simple citizen-facing interface.
act_filter_option = "Auto-detect"
use_query_rewriting = True
fetch_k = 20
rerank_top_n = 10
final_k = 5
lambda_mult = 0.6
show_sources = True

# Streamlit Cloud Secrets are checked first; local environment variables are fallback.
gemini_key = os.getenv("GEMINI_API_KEY", "")
try:
    gemini_key = st.secrets.get("GEMINI_API_KEY", gemini_key) or gemini_key
except Exception:
    pass

if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key
else:
    st.error("GEMINI_API_KEY is missing. Add it to Streamlit Cloud Secrets or your local environment.")
    st.stop()


# ==================================================
# 6. DETERMINISTIC RTI SECTION & RULE INDEX
# ==================================================

RTI_SECTION_REFERENCE = {
    "Section 2(f)": ("RTI Act, 2005", "Definition of 'Information' (records, memos, e-mails, electronic data, private body info accessible by public authority)"),
    "Section 2(h)": ("RTI Act, 2005", "Definition of 'Public Authority' (constitutional, statutory, government-owned/controlled/substantially financed bodies & NGOs)"),
    "Section 2(j)": ("RTI Act, 2005", "Definition of 'Right to Information' (inspection of work/records, certified copies, samples, electronic printouts)"),
    "Section 3": ("RTI Act, 2005", "Right to Information (granted to all citizens)"),
    "Section 4": ("RTI Act, 2005", "Obligations of Public Authorities (suo motu proactive disclosure within 120 days & annual updates)"),
    "Section 5": ("RTI Act, 2005", "Designation of PIOs & APIOs (+5 days added when filed via APIO)"),
    "Section 6": ("RTI Act, 2005", "Request for Obtaining Information (in writing/electronic mode; no reason required; 5-day transfer rule under Sec 6(3))"),
    "Section 7": ("RTI Act, 2005", "Disposal of Request (30-day standard limit; 48 hours for life or liberty; free if delayed beyond deadline)"),
    "Section 8": ("RTI Act, 2005", "Exemption from Disclosure of Information (national security, trade secrets, fiduciary info, investigation, personal info under Sec 8(1)(j))"),
    "Section 9": ("RTI Act, 2005", "Grounds for Rejection (infringement of copyright subsisting in a person other than the State)"),
    "Section 10": ("RTI Act, 2005", "Severability (partial disclosure of non-exempt parts of a record)"),
    "Section 11": ("RTI Act, 2005", "Third Party Information (5-day notice to third party, 10 days for representation, 40-day total disposal limit)"),
    "Section 18": ("RTI Act, 2005", "Powers and Functions of Information Commissions (direct complaints & civil court inquiry powers)"),
    "Section 19": ("RTI Act, 2005", "Appeal (First Appeal within 30 days; Second Appeal to CIC/SIC within 90 days)"),
    "Section 20": ("RTI Act, 2005", "Penalties (₹250 per day up to ₹25,000 maximum + disciplinary action recommendation)"),
    "Section 22": ("RTI Act, 2005", "Act to Have Overriding Effect (overrides Official Secrets Act, 1923 and inconsistent laws)"),
    "Section 24": ("RTI Act, 2005", "Act Not to Apply to Certain Organisations (Second Schedule intelligence/security agencies, except corruption & human rights allegations — 45 days)"),
    "Rule 3": ("RTI Rules, 2012", "Application Fee (₹10 fee; ordinarily not exceeding 500 words excluding annexures)"),
    "Rule 4": ("RTI Rules, 2012", "Fees for Providing Information (₹2/page A-3/A-4; first hour of inspection free, ₹5/subsequent hour; ₹50/diskette)"),
    "Rule 5": ("RTI Rules, 2012", "Exemption from Payment of Fee (Below Poverty Line / BPL applicants with valid certificate)"),
    "Rule 6": ("RTI Rules, 2012", "Mode of Payment of Fee (cash against receipt, DD/banker's cheque/IPO, or electronic means)"),
    "Rule 8": ("RTI Rules, 2012", "Appeal to the Commission (mandatory verified documents list for Second Appeal to CIC)"),
}

# Curated cross-references between the entries of the index above (UI navigation only).
RELATED_REFERENCES = {
    "Section 2(f)": ["Section 2(h)", "Section 2(j)", "Section 3"],
    "Section 2(h)": ["Section 2(f)", "Section 4", "Section 24"],
    "Section 2(j)": ["Section 2(f)", "Section 3", "Section 6"],
    "Section 3": ["Section 2(f)", "Section 6", "Section 8"],
    "Section 4": ["Section 2(h)", "Section 5", "Section 6"],
    "Section 5": ["Section 4", "Section 6", "Section 7"],
    "Section 6": ["Section 5", "Section 7", "Section 11", "Rule 3"],
    "Section 7": ["Section 6", "Section 11", "Section 19", "Section 20", "Rule 4"],
    "Section 8": ["Section 9", "Section 10", "Section 22", "Section 24"],
    "Section 9": ["Section 8", "Section 10"],
    "Section 10": ["Section 8", "Section 9"],
    "Section 11": ["Section 6", "Section 7", "Section 8"],
    "Section 18": ["Section 19", "Section 20"],
    "Section 19": ["Section 7", "Section 18", "Section 20", "Rule 8"],
    "Section 20": ["Section 7", "Section 18", "Section 19"],
    "Section 22": ["Section 8", "Section 24"],
    "Section 24": ["Section 2(h)", "Section 8", "Section 22"],
    "Rule 3": ["Section 6", "Rule 4", "Rule 5", "Rule 6"],
    "Rule 4": ["Section 7", "Rule 3", "Rule 5", "Rule 6"],
    "Rule 5": ["Rule 3", "Rule 4", "Rule 6"],
    "Rule 6": ["Rule 3", "Rule 4", "Rule 5"],
    "Rule 8": ["Section 18", "Section 19"],
}


# ==================================================
# 7. LOAD QDRANT HYBRID VECTOR STORE & RERANKER
# ==================================================

@st.cache_resource(
    show_spinner="Loading all-MiniLM-L6-v2, Qdrant/bm25, Cross-Encoder Reranker & RTI_qdrant.db..."
)
def load_retrieval_models():
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            f"RTI_qdrant.db not found at: {QDRANT_PATH}. "
            "Extract RTI_qdrant.db.zip into the project root or Data/ folder."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    client = QdrantClient(path=str(QDRANT_PATH), read_only=True)

    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found in {QDRANT_PATH}. "
            f"Available collections: {collections}"
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    return vector_store, client, embeddings, reranker


try:
    vector_store, qdrant_client, embeddings, reranker = load_retrieval_models()
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()


# ==================================================
# 8. GEMINI MODEL & QUERY REWRITER
# ==================================================

@st.cache_resource
def load_llm_and_rewriter():
    llm_instance = init_chat_model("google_genai:gemini-3.5-flash-lite")

    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a legal search query optimizer for the Indian RTI Act, 2005 and RTI Rules, 2012. "
            "Rewrite the user's question into a concise, standalone keyword-rich search query. "
            "Expand abbreviations (e.g., PIO -> Public Information Officer, BPL -> Below Poverty Line) "
            "and preserve any Section or Rule numbers. Output ONLY the rewritten query.",
        ),
        ("human", "{question}"),
    ])
    rewriter_chain = rewrite_prompt | llm_instance | StrOutputParser()
    return llm_instance, rewriter_chain


try:
    llm, rewrite_chain = load_llm_and_rewriter()
except Exception as e:
    st.error(f"Gemini Initialization Error: {e}")
    st.stop()


# ==================================================
# 9. ADVANCED RETRIEVAL PIPELINE
# ==================================================

def detect_rti_provisions(query: str) -> str:
    """Detects explicit Section or Rule numbers in the user's prompt for quick statutory context."""
    notes = []
    seen = set()

    for match in re.finditer(
        r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)(?:\(([a-z0-9]+)\))?\b",
        query,
        flags=re.IGNORECASE,
    ):
        sec_num = match.group(1)
        sub = f"({match.group(2).lower()})" if match.group(2) else ""
        keys_to_check = [f"Section {sec_num}{sub}", f"Section {sec_num}"]
        for k in keys_to_check:
            if k in RTI_SECTION_REFERENCE and k not in seen:
                seen.add(k)
                act, desc = RTI_SECTION_REFERENCE[k]
                notes.append(f"- **{k}** ({act}): {desc}")

    for match in re.finditer(r"\bRule\s*(\d+)\b", query, flags=re.IGNORECASE):
        r_key = f"Rule {match.group(1)}"
        if r_key in RTI_SECTION_REFERENCE and r_key not in seen:
            seen.add(r_key)
            act, desc = RTI_SECTION_REFERENCE[r_key]
            notes.append(f"- **{r_key}** ({act}): {desc}")

    return "\n".join(notes)


def rewrite_query(question: str) -> str:
    try:
        rewritten = rewrite_chain.invoke({"question": question}).strip()
        return rewritten or question
    except Exception:
        return question


def build_metadata_filter(
    question: str, filter_mode: str = "Auto-detect"
) -> tuple[Optional[Filter], Optional[str]]:
    """Build a Qdrant Filter on metadata.act_name based on sidebar selection or auto-detection."""
    if filter_mode == "All Documents":
        return None, None

    if filter_mode in ("Right to Information Act, 2005", "Right to Information Rules, 2012"):
        act_name = filter_mode
    else:
        q_lower = question.lower()
        if "rules, 2012" in q_lower or "rti rules" in q_lower:
            act_name = "Right to Information Rules, 2012"
        elif "act, 2005" in q_lower or "rti act" in q_lower:
            act_name = "Right to Information Act, 2005"
        else:
            act_name = None

    if not act_name:
        return None, None

    return (
        Filter(
            must=[
                FieldCondition(
                    key="metadata.act_name",
                    match=MatchValue(value=act_name),
                )
            ]
        ),
        act_name,
    )


def rerank_docs(query: str, docs: List[Document], top_n: int = 10) -> List[Document]:
    if not docs:
        return []
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]


def apply_mmr(
    query: str,
    docs: List[Document],
    k: int = 5,
    lambda_mult: float = 0.6,
) -> List[Document]:
    """Select k diverse yet relevant documents using normalized dense embeddings."""
    if len(docs) <= k:
        return docs

    q_vec = np.array(embeddings.embed_query(query), dtype=np.float32)
    d_vecs = np.array(embeddings.embed_documents([d.page_content for d in docs]), dtype=np.float32)

    # Embeddings are L2-normalized, so dot product == cosine similarity
    sim_to_query = d_vecs @ q_vec
    selected_indices: List[int] = [int(np.argmax(sim_to_query))]
    candidate_indices = [i for i in range(len(docs)) if i != selected_indices[0]]

    while len(selected_indices) < k and candidate_indices:
        best_idx = None
        best_score = -1e9
        for idx in candidate_indices:
            redundancy = max(float(d_vecs[idx] @ d_vecs[s]) for s in selected_indices)
            mmr_score = lambda_mult * float(sim_to_query[idx]) - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

    return [docs[i] for i in selected_indices]


def advanced_retrieve(
    question: str,
    filter_mode: str = "Auto-detect",
    do_rewrite: bool = True,
    fetch_k_val: int = 20,
    rerank_n: int = 10,
    final_k_val: int = 5,
    lambda_val: float = 0.6,
) -> tuple[str, List[Document], dict]:
    provision_note = detect_rti_provisions(question)

    # 1. Query Rewriting
    rewritten_q = rewrite_query(question) if do_rewrite else question

    # 2. Metadata Filtering
    qdrant_filter, applied_act = build_metadata_filter(question, filter_mode=filter_mode)

    # 3. Hybrid RAG Search (Dense + BM25 + RRF)
    candidates = vector_store.similarity_search(
        query=rewritten_q,
        k=fetch_k_val,
        filter=qdrant_filter,
    )

    # 4. Cross-Encoder Reranking
    reranked = rerank_docs(rewritten_q, candidates, top_n=min(rerank_n, len(candidates)))

    # 5. Maximal Marginal Relevance (MMR)
    final_docs = apply_mmr(
        rewritten_q,
        reranked,
        k=min(final_k_val, len(reranked)),
        lambda_mult=lambda_val,
    )

    debug_info = {
        "rewritten_query": rewritten_q,
        "applied_filter": applied_act or "None (All Documents)",
        "hybrid_count": len(candidates),
        "rerank_count": len(reranked),
        "mmr_count": len(final_docs),
    }

    return provision_note, final_docs, debug_info


def format_docs(docs: List[Document]) -> str:
    formatted = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata
        act_name = meta.get("act_name", "Right to Information Document")
        source_file = meta.get("source_file", "Unknown")
        formatted.append(
            f"[Chunk {idx} | Document: {act_name} | File: {source_file}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


# ==================================================
# 10. PROMPT TEMPLATE & GENERATION CHAIN
# ==================================================

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert legal assistant for the Indian Right to Information (RTI) Act, 2005
        and the Right to Information Rules, 2012.

        Answer the user's question strictly using ONLY the provided Statutory Reference Notes
        and Retrieved Context.

        STRICT CITATION RULES:
        1. Every legal rule, timeline, fee, exemption, or penalty MUST include an inline citation
           such as [RTI Act, 2005, Section 7(1)] or [RTI Rules, 2012, Rule 3].
        2. Highlight exact statutory timelines (e.g., 30 days, 48 hours, 5 days, 90 days) and exact
           rupee amounts (e.g., ₹10 application fee, ₹2 per page, ₹250/day up to ₹25,000 penalty)
           accurately when present in the context.
        3. End every response with a 'Sources Cited' bullet list naming the document(s) and
           Section/Rule numbers relied upon.
        4. If the answer is not present in the provided context, state:
           "I could not find that information in the provided RTI documents."
        5. Do not hallucinate or rely on outside assumptions. Use clear bullet points. This assistant
           provides general statutory information and is not a substitute for formal legal advice.
        """,
    ),
    (
        "human",
        """
        Detected Statutory Reference Notes:
        {provision_notes}

        Retrieved RTI Act & Rules Context:
        {context}

        User Question:
        {question}
        """,
    ),
])

answer_chain = prompt_template | llm | StrOutputParser()


# ==================================================
# 11. UI HELPERS
# ==================================================

def section_head(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sec-head"><h2>{title}</h2><p>{subtitle}</p><div class="sec-rule"></div></div>',
        unsafe_allow_html=True,
    )


def render_pipeline(question: str, debug: dict, rewrite_on: bool, has_answer_context: bool) -> None:
    """Visualise the real retrieval stages using values from debug_info."""
    q_short = question if len(question) <= 110 else question[:107] + "..."
    rewritten = debug["rewritten_query"] if rewrite_on else "Rewriting disabled (original question used)"
    gemini_val = (
        f"Answer generated from {debug['mmr_count']} retrieved chunk(s)"
        if has_answer_context
        else "No chunks retrieved: fallback message returned"
    )
    stages = [
        ("💬", "User Question", q_short),
        ("✏️", "Query Rewriting", rewritten),
        ("🏷️", "Metadata Filtering", debug["applied_filter"]),
        ("🔀", "Hybrid Retrieval (Dense + BM25)", f"{debug['hybrid_count']} candidates retrieved"),
        ("🎯", "Cross-Encoder Reranking", f"{debug['rerank_count']} documents kept"),
        ("🧩", "MMR Selection", f"{debug['mmr_count']} final chunks selected"),
        ("✨", "Gemini Response", gemini_val),
    ]
    body = "".join(
        '<div class="pipe-stage">'
        f'<div class="pipe-ico">{icon}</div>'
        '<div class="pipe-body">'
        f'<div class="pipe-label">{html.escape(label)}</div>'
        f'<div class="pipe-val">{html.escape(str(value))}</div>'
        "</div></div>"
        for icon, label, value in stages
    )
    st.markdown(f'<div class="pipe">{body}</div>', unsafe_allow_html=True)


def render_user_message(text: str) -> None:
    st.markdown(
        '<div class="user-tag">You</div>'
        f'<div class="user-row"><div class="user-bubble">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_assistant_message(msg: dict, show_src: bool) -> None:
    st.markdown('<div class="ai-label">⚖️ Legal Guidance</div>', unsafe_allow_html=True)

    if show_src and msg.get("notes"):
        st.markdown(
            '<div class="mapping-box"><strong>📌 Matched Statutory Provisions (📜 RTI Sections)</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown(msg["notes"])

    st.markdown(msg["content"])

    if msg.get("error"):
        st.error(f"Error: {msg['error']}")

    debug = msg.get("debug")
    if show_src and debug:
        with st.expander("🛠️ Advanced RAG Pipeline Trace"):
            render_pipeline(
                msg.get("question", ""),
                debug,
                msg.get("rewrite_on", True),
                bool(msg.get("docs")),
            )
            st.markdown(
                f"- **Rewritten Query:** `{debug['rewritten_query']}`\n"
                f"- **Metadata Filter:** `{debug['applied_filter']}`\n"
                f"- **Stage Flow:** Hybrid `{debug['hybrid_count']}` "
                f"→ Reranker `{debug['rerank_count']}` "
                f"→ MMR `{debug['mmr_count']}` final chunks"
            )

    docs = msg.get("docs") or []
    if show_src and docs:
        with st.expander(f"📚 View Final RTI Chunks ({len(docs)} passages)"):
            for index, d in enumerate(docs, start=1):
                text = d["text"]
                st.markdown(
                    f'<div class="passage-meta"><strong>[{index}] {html.escape(d["act"])}</strong>'
                    f' &nbsp;•&nbsp; Source file: <code>{html.escape(d["src"])}</code></div>'
                    f'<div class="passage">{html.escape(text[:900] + ("..." if len(text) > 900 else ""))}</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("📋 Copy answer"):
        st.caption("Use the copy icon at the top-right of the box below.")
        st.code(msg["content"], language=None)


def conversation_as_text() -> str:
    lines = ["RTI Mitra - RTI Conversation", "=" * 28, ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "RTI Mitra"
        lines.append(f"{who}:\n{m['content']}\n")
    lines.append(
        "Disclaimer: RTI Mitra provides AI-assisted statutory information for educational purposes. "
        "It is not an official government service or a substitute for professional legal advice."
    )
    return "\n".join(lines)


# ==================================================
# 12. PAGE: ASK RTI MITRA
# ==================================================

PROMPT_CARDS = [
    ("⏳", "RTI Response Time", "Within how many days must a PIO respond to an RTI request, and what is the timeline if it concerns life or liberty?"),
    ("💰", "RTI Application Fees", "What is the application fee and word limit under RTI Rules, 2012, and who is exempted from paying fees?"),
    ("⚖️", "Penalties for Delay", "What happens if a Public Information Officer fails to reply within 30 days, and what penalty can the Commission impose under Section 20?"),
    ("📑", "First & Second Appeals", "What are the time limits and required documents for filing a First Appeal and a Second Appeal to the Central Information Commission?"),
    ("🚫", "Rejected Applications", "What happens if an RTI application is rejected?"),
    ("📜", "Citizen Rights", "What information can citizens request under RTI?"),
]


def render_prompt_cards(prefix: str) -> None:
    cols = st.columns(2)
    for i, (icon, heading, question) in enumerate(PROMPT_CARDS):
        with cols[i % 2]:
            st.markdown(
                '<div class="prompt-card">'
                f'<div class="pc-head"><span class="pc-icon">{icon}</span>'
                f'<span class="pc-title">{html.escape(heading)}</span></div>'
                f'<div class="pc-desc">{html.escape(question)}</div></div>',
                unsafe_allow_html=True,
            )
            st.button(
                f"Ask this question",
                key=f"{prefix}_card_{i}",
                on_click=ask_question,
                args=(question,),
                use_container_width=True,
            )


def render_chat_page() -> None:
    section_head(
        "💬 Ask RTI Mitra",
        "Query filing procedures, fees, BPL exemptions, 30-day / 48-hour timelines, Section 8 exemptions, "
        "First/Second Appeals, or penalties against PIOs.",
    )

    has_messages = bool(st.session_state.messages)

    tool_cols = st.columns([3, 1, 1])
    with tool_cols[1]:
        st.download_button(
            "⬇️ Download chat",
            data=conversation_as_text(),
            file_name="rti_mitra_conversation.txt",
            mime="text/plain",
            disabled=not has_messages,
            use_container_width=True,
            key="download_chat",
        )
    with tool_cols[2]:
        st.button(
            "🗑️ Clear chat",
            on_click=clear_chat,
            disabled=not has_messages,
            use_container_width=True,
            key="clear_main",
        )

    if not has_messages:
        st.markdown(
            '<div class="empty"><div class="empty-ring">⚖️</div>'
            "<h3>Ask your first question</h3>"
            "<p>RTI Mitra answers from the Right to Information Act, 2005 and RTI Rules, 2012, "
            "with Section and Rule citations. Choose a suggested question below or type your own.</p></div>",
            unsafe_allow_html=True,
        )
        st.markdown("**💡 Suggested legal questions**")
        render_prompt_cards("empty")
    else:
        with st.expander("💡 Suggested legal questions"):
            render_prompt_cards("hist")

    # Display previous messages
    for message in st.session_state.messages:
        if message["role"] == "user":
            render_user_message(message["content"])
        else:
            with st.chat_message("assistant", avatar="⚖️"):
                render_assistant_message(message, show_sources)

    # Chat input
    user_query = st.chat_input(
        "Ask RTI Mitra about RTI laws, fees, appeals, sections, penalties, or citizen rights..."
    )

    if st.session_state.pending_question:
        user_query = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_query:
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
        })

        render_user_message(user_query)

        with st.chat_message("assistant", avatar="⚖️"):
            with st.spinner(
                "🔎 Running Query Rewriting → Metadata Filter → Hybrid Search → Cross-Encoder Reranker → MMR..."
            ):
                try:
                    provision_note, retrieved_docs, debug_info = advanced_retrieve(
                        user_query,
                        filter_mode=act_filter_option,
                        do_rewrite=use_query_rewriting,
                        fetch_k_val=fetch_k,
                        rerank_n=rerank_top_n,
                        final_k_val=final_k,
                        lambda_val=lambda_mult,
                    )

                    if not retrieved_docs:
                        answer = "I could not find that information in the provided RTI documents."
                    else:
                        context = format_docs(retrieved_docs)
                        answer = answer_chain.invoke({
                            "provision_notes": provision_note or "None explicitly matched.",
                            "context": context,
                            "question": user_query,
                        })

                    new_msg = {
                        "role": "assistant",
                        "content": answer,
                        "question": user_query,
                        "notes": provision_note,
                        "debug": debug_info,
                        "rewrite_on": use_query_rewriting,
                        "docs": [
                            {
                                "act": d.metadata.get("act_name", "RTI Document"),
                                "src": d.metadata.get("source_file", "Unknown"),
                                "text": d.page_content,
                            }
                            for d in retrieved_docs
                        ],
                    }

                except Exception as e:
                    new_msg = {
                        "role": "assistant",
                        "content": "Something went wrong while processing your question.",
                        "error": str(e),
                    }

            render_assistant_message(new_msg, show_sources)

        st.session_state.messages.append(new_msg)
        st.rerun()


# ==================================================
# 13. PAGE: EXPLORE RTI LAWS (KNOWLEDGE DASHBOARD)
# ==================================================

KNOWLEDGE_CARDS = [
    (
        "🏛️", "RTI Act, 2005", "navy",
        ["Act No. 22 of 2005", "31 Sections & 2 Schedules", "Citizens' right to access public authority records"],
        "Section 3", "Explore Section 3",
    ),
    (
        "⏱️", "Response Timelines", "saffron",
        ["30 days: standard reply", "48 hours: life or liberty", "+5 days when filed via an APIO"],
        "Section 7", "Explore Section 7",
    ),
    (
        "⚖️", "Appeals & Penalties", "maroon",
        ["First Appeal within 30 days", "Second Appeal within 90 days", "₹250/day penalty, max ₹25,000"],
        "Section 19", "Explore Section 19",
    ),
    (
        "📑", "RTI Rules, 2012", "green",
        ["₹10 application fee", "₹2 per A-3/A-4 page", "Free for BPL applicants"],
        "Rule 3", "Explore Rule 3",
    ),
]


def render_laws_page() -> None:
    section_head(
        "📚 Explore RTI Laws",
        "A quick map of the Right to Information framework. Open any card to read it in the Section & Rule Explorer.",
    )

    cols = st.columns(2)
    for i, (icon, title, tone, points, item, btn_label) in enumerate(KNOWLEDGE_CARDS):
        with cols[i % 2]:
            lis = "".join(f"<li>{html.escape(p)}</li>" for p in points)
            st.markdown(
                f'<div class="k-card {tone}">'
                f'<div class="pc-head"><span class="pc-icon">{icon}</span>'
                f'<span class="pc-title">{html.escape(title)}</span></div>'
                f'<ul class="k-points">{lis}</ul></div>',
                unsafe_allow_html=True,
            )
            st.button(
                btn_label,
                key=f"kcard_{i}",
                on_click=open_lookup,
                args=(item,),
                use_container_width=True,
            )

    st.markdown("### Key timelines at a glance")
    st.markdown(
        "| Situation | Time limit | Provision |\n"
        "|---|---|---|\n"
        "| Standard request | 30 days | Section 7 |\n"
        "| Life or liberty of a person | 48 hours | Section 7 |\n"
        "| Request filed via an Assistant PIO | +5 days | Section 5 |\n"
        "| Third-party information | 40 days total | Section 11 |\n"
        "| First Appeal | within 30 days | Section 19 |\n"
        "| Second Appeal to CIC/SIC | within 90 days | Section 19 |\n"
        "| Security agencies (corruption / human rights allegations) | 45 days | Section 24 |"
    )


# ==================================================
# 14. PAGE: SECTION & RULE EXPLORER
# ==================================================

def render_lookup_page() -> None:
    section_head(
        "🔎 Section & Rule Explorer",
        "Browse key sections of the RTI Act, 2005 and rules of the RTI Rules, 2012, "
        "or query the hybrid vector store directly for any section.",
    )

    search_col, type_col = st.columns([3, 2])
    with search_col:
        st.text_input(
            "🔍 Search sections & rules",
            key="lookup_search",
            placeholder="e.g. appeal, fee, Section 7, penalty, BPL...",
        )
    with type_col:
        st.radio(
            "Show",
            ["All", "RTI Act, 2005", "RTI Rules, 2012"],
            key="lookup_type",
            horizontal=True,
        )

    needle = st.session_state.lookup_search.strip().lower()
    type_pick = st.session_state.lookup_type
    options = [
        k
        for k, (a, s) in RTI_SECTION_REFERENCE.items()
        if (type_pick == "All" or a == type_pick)
        and (not needle or needle in k.lower() or needle in s.lower() or needle in a.lower())
    ]

    if not options:
        st.info("No sections or rules match your search. Try a different keyword or show all entries.")
        return

    if st.session_state.lookup_item not in options:
        st.session_state.lookup_item = options[0]

    selected_item = st.selectbox(
        "Select a Section or Rule",
        options=options,
        key="lookup_item",
        format_func=lambda k: f"{k} ({RTI_SECTION_REFERENCE[k][0]}) — {RTI_SECTION_REFERENCE[k][1][:75]}...",
    )

    act_label, summary = RTI_SECTION_REFERENCE[selected_item]
    kind = "rule" if "Rules" in act_label else "act"
    st.markdown(
        f'<div class="ref-card {kind}"><span class="ref-tag">{html.escape(act_label)}</span>'
        f'<div class="ref-title">📜 {html.escape(selected_item)}</div>'
        f'<div class="ref-sum">{html.escape(summary)}</div></div>',
        unsafe_allow_html=True,
    )

    related = [r for r in RELATED_REFERENCES.get(selected_item, []) if r in RTI_SECTION_REFERENCE]
    if related:
        with st.expander("📚 Related Statutory References", expanded=False):
            rel_cols = st.columns(2)
            for i, r in enumerate(related):
                r_act, r_sum = RTI_SECTION_REFERENCE[r]
                r_kind = "rule" if "Rules" in r_act else "act"
                with rel_cols[i % 2]:
                    st.markdown(
                        f'<div class="ref-card {r_kind}"><span class="ref-tag">{html.escape(r_act)}</span>'
                        f'<div class="ref-title" style="font-size:19px">{html.escape(r)}</div>'
                        f'<div class="ref-sum" style="font-size:13.5px">{html.escape(r_sum)}</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.button(
                        f"Open {r}",
                        key=f"rel_{selected_item}_{r}",
                        on_click=open_lookup,
                        args=(r,),
                        use_container_width=True,
                    )

    if st.button(f"🔎 Retrieve Full Statutory Text for {selected_item}", key="retrieve_btn"):
        with st.spinner(f"Fetching passages for {selected_item}..."):
            filter_target = (
                "Right to Information Rules, 2012"
                if "Rules" in act_label
                else "Right to Information Act, 2005"
            )
            try:
                _, sec_docs, _ = advanced_retrieve(
                    f"Explain {selected_item} of {act_label} in detail",
                    filter_mode=filter_target,
                    do_rewrite=False,
                    fetch_k_val=15,
                    rerank_n=8,
                    final_k_val=3,
                    lambda_val=0.6,
                )
                st.session_state.lookup_cache[selected_item] = [
                    {"src": d.metadata.get("source_file", "Unknown"), "text": d.page_content}
                    for d in sec_docs
                ]
            except Exception as e:
                st.error(f"Retrieval error: {e}")

    cached = st.session_state.lookup_cache.get(selected_item)
    if cached is not None:
        st.markdown("#### ⚖️ Full Retrieved Legal Context")
        if not cached:
            st.info("No passages were retrieved for this entry.")
        for idx, p in enumerate(cached, start=1):
            with st.expander(f"Passage {idx} — {p['src']}", expanded=(idx == 1)):
                st.markdown(f'<div class="passage">{html.escape(p["text"])}</div>', unsafe_allow_html=True)


# ==================================================
# 15. PAGE: ABOUT RTI
# ==================================================

def render_about_page() -> None:
    section_head(
        "🏛️ About RTI",
        "Understanding the Right to Information Act, 2005 & Rules, 2012",
    )

    if IMAGE_PATH.exists():
        st.image(str(IMAGE_PATH), use_container_width=True)

    rti_details = [
        (
            "📜 Core Citizen Rights (Sections 3, 4 & 6)",
            "Every Indian citizen has the legal right to inspect public works/documents, take certified "
            "copies or samples, and obtain electronic records. Applicants do not need to give any reason "
            "for seeking information (Section 6(2)).",
        ),
        (
            "⏱️ Mandatory Response Timelines (Sections 5, 6(3), 7 & 11)",
            "Standard requests must be answered within 30 days (+5 days if filed via an Assistant PIO "
            "or transferred to another department). Requests concerning life or liberty must be answered "
            "within 48 hours. Third-party information requests carry a 40-day limit.",
        ),
        (
            "💰 Application & Copying Fees (RTI Rules, 2012 — Rules 3 to 6)",
            "The standard application fee is ₹10 (ordinarily up to 500 words). Photocopies cost ₹2 per "
            "A-3/A-4 page, and the first hour of record inspection is free (₹5 per subsequent hour). "
            "BPL citizens are completely exempt, and information must be provided free of cost if the "
            "PIO misses the 30-day deadline (Section 7(6)).",
        ),
        (
            "⚖️ Exemptions, Appeals & Penalties (Sections 8, 19 & 20)",
            "Section 8 lists narrow exemptions (national security, trade secrets, fiduciary data, "
            "investigation interference, personal data), subject to a public interest override (Section 8(2)). "
            "Denied or unanswered requests can be challenged via a First Appeal (within 30 days) and a "
            "Second Appeal to the Information Commission (within 90 days), which can penalize errant "
            "PIOs ₹250/day up to ₹25,000.",
        ),
    ]

    for title, description in rti_details:
        with st.expander(title):
            st.write(description)

    st.info(
        "Architecture: Query Rewriting (Gemini 3.5 Flash-Lite) + Metadata Filtering (`metadata.act_name`) "
        "+ Hybrid Vector Retrieval (`all-MiniLM-L6-v2` Dense + `Qdrant/bm25` Sparse with RRF) "
        "+ Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`) + MMR Diversity + Deterministic Section/Rule Reference."
    )


# ==================================================
# 17. NAVIGATION & PAGE ROUTING
# ==================================================

st.radio(
    "Navigation",
    NAV_ITEMS,
    key="nav",
    horizontal=True,
    label_visibility="collapsed",
)

current_page = st.session_state.nav

if current_page == NAV_CHAT:
    render_chat_page()
elif current_page == NAV_LAWS:
    render_laws_page()
elif current_page == NAV_LOOKUP:
    render_lookup_page()
elif current_page == NAV_ABOUT:
    render_about_page()


# ==================================================
# 18. FOOTER
# ==================================================

st.markdown(
    """
<div class="footer">
<div class="footer-brand">⚖️ RTI Mitra</div>
Making the Right to Information More Accessible<br>
RTI Act, 2005 &nbsp;|&nbsp; RTI Rules, 2012<br>
Powered by: Streamlit • LangChain • Qdrant • Gemini
<div class="footer-disc">RTI Mitra provides AI-assisted statutory information for educational purposes. It is not an official government service or a substitute for professional legal advice.</div>
</div>
""",
    unsafe_allow_html=True,
)
