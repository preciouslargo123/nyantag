"""NyanTag - the cat adoption listing assistant (booth app).

Run from the project folder:
    python -m streamlit run app/streamlit_app.py

Pages:
  Listing Checker   upload photos + listing details -> report card, before/after fixes, save
  My Listings       dashboard of saved (and demo) listings, highest risk first
  Insights          what the data says about adoption speed (EDA figures)
  Model Results     how well the two models perform, with the evidence
  About             problem, data, method, team, limitations
"""
import base64
import html
import json
import re
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import storage  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(page_title="NyanTag", page_icon=str(Path(__file__).resolve().parent / "static" / "nyantag_icon.png"),
                   layout="wide")
FIG = config.FIGURES
REPORTS = config.REPORTS
MODELS_DIR = config.MODELS
YES_NO = {"Yes": 1, "No": 2, "Not sure": 3}
GENDER = {"Male": 1, "Female": 2, "Mixed group": 3}
SIZE = {"Small": 1, "Medium": 2, "Large": 3, "Extra large": 4}
FUR = {"Short": 1, "Medium": 2, "Long": 3}
HEALTH = {"Healthy": 1, "Minor injury": 2, "Serious injury": 3}
STATUS_ICON = {"good": "✅", "tip": "⚠️", "soft": "💡", "info": "ℹ️"}
BAND_ICON = {"Low risk": "✅", "Medium risk": "⚠️", "High risk": "🚨"}
# Each risk band has a strong colour (text, bars) and a pastel card colour. Always shown with icon + label.
BAND_COLOR = {"Low risk": "#4E8A1E", "Medium risk": "#C77700", "High risk": "#D23668"}
BAND_CARD = {"Low risk": "green", "Medium risk": "yellow", "High risk": "pink"}
ORANGE = "#F7731C"
STATIC = Path(__file__).resolve().parent / "static"

# The model learned fees in Malaysian ringgit (PetFinder.my data). Users type pesos; we convert.
# Approximate rate (Nov 2026): 1 MYR is about 15 PHP. Change this if the rate moves a lot.
PHP_PER_MYR = 15.0


def pesos_to_ringgit(pesos):
    if pesos <= 0:
        return 0
    return max(1, round(pesos / PHP_PER_MYR))

CSS = """
<style>
/* ---------- frame: white page, full-height maroon sidebar on the left ---------- */
.stApp { background: #FFFFFF; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding: 2.4rem 2.6rem 3rem !important; max-width: 1400px; }
[data-testid="stSidebar"][data-collapsed="false"] { width: 220px !important; min-width: 220px !important; max-width: 220px !important; }
[data-testid="stSidebar"] { border-right: none !important; }
[data-testid="stSidebarContent"] { display: flex; flex-direction: column; padding-left: 0 !important; padding-right: 0 !important; }
[data-testid="stSidebarResizeHandle"] { display: none; }

/* order: logo, menu, then the account pinned to the bottom */
[data-testid="stSidebarHeader"] { order: 0; height: auto !important; min-height: 0 !important; justify-content: space-between;
    align-items: center; padding: 1.3rem 0.6rem 0 1.1rem !important; margin: 0 !important; }
[data-testid="stSidebarNav"] { order: 1; padding: 1.3rem 0.75rem 0.5rem !important; margin: 0 !important; }
[data-testid="stSidebarContent"] { position: relative; }
[data-testid="stSidebarUserContent"] { position: absolute !important; left: 0.75rem; right: 0.75rem; bottom: 1.1rem !important;
    padding: 0 !important; background: #FFF8F1; }
[data-testid="stSidebarUserContent"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"] { margin: 0 !important; }
[data-testid="stSidebarLogo"], [data-testid="stLogo"] { height: 2.3rem !important; width: auto !important; max-width: 11rem !important; }
[data-testid="stSidebarCollapseButton"] button { color: #B08A7E !important; }
[data-testid="stSidebarNavSeparator"] { display: none !important; }

/* menu: brown text, solid orange pill on the current page */
[data-testid="stSidebarNavItems"] { padding: 0; }
[data-testid="stSidebarNav"] a { border-radius: 12px; padding: 0.38rem 0.7rem; margin: 0.12rem 0; gap: 0.7rem; }
[data-testid="stSidebarNav"] a span { color: #5E4038 !important; font-weight: 700; font-size: 0.92rem; }
[data-testid="stSidebarNav"] a [data-testid="stIconMaterial"] { color: #B08A7E !important; font-size: 1.15rem; }
[data-testid="stSidebarNav"] a:hover { background: #FBEBDD; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #F7731C !important; box-shadow: 0 8px 16px -10px rgba(247, 115, 28, 0.95); }
[data-testid="stSidebarNav"] a[aria-current="page"] span,
[data-testid="stSidebarNav"] a[aria-current="page"] [data-testid="stIconMaterial"] { color: #FFFFFF !important; }

/* account, pinned to the bottom with a rule above */
.sb-user { display: flex; align-items: center; gap: 0.65rem; padding: 0.9rem 0.45rem 0; border-top: 1px solid #F3E4D6; }
.sb-user img { width: 2.3rem; height: 2.3rem; border-radius: 50%; object-fit: cover; flex: none; }
.sb-user .sb-user__name { color: #2A1410; font-weight: 800; font-size: 0.9rem; line-height: 1.2; white-space: nowrap; }
.sb-user .sb-user__role { color: #9A8A84; font-weight: 700; font-size: 0.78rem; }

/* ---------- type ---------- */
h1 { font-family: "Lilita One", sans-serif !important; font-weight: 400 !important; color: #F7731C !important;
     font-size: 3rem !important; letter-spacing: 0.01em; line-height: 1.05 !important; text-shadow: 2px 2px 0 #3A0F0B; }
h2, h3 { font-family: "Nunito", sans-serif !important; font-weight: 800 !important; color: #2A1410 !important; letter-spacing: -0.01em; }
.lede { font-size: 1.08rem; color: #6B4A40; max-width: none; margin: -0.2rem 0 1.6rem; line-height: 1.55; font-weight: 600; }

/* ---------- inputs and buttons ---------- */
[data-testid="stForm"] { background: #FFFFFF; border: 2px solid #F1ECE8 !important; border-radius: 24px; padding: 1.6rem 1.8rem; }
.stButton button, [data-testid="stFormSubmitButton"] button { border-radius: 999px !important; font-weight: 800; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: #F7731C !important; border-color: #F7731C !important; box-shadow: 0 8px 18px -10px rgba(247, 115, 28, 0.9); }
[data-testid="stExpander"] details { border-radius: 18px; border-color: #F1ECE8; }

/* ---------- pastel cards (HTML) ---------- */
.card { position: relative; overflow: hidden; border-radius: 24px; padding: 1.2rem 1.3rem 1.3rem; min-height: 12.2rem;
        background: var(--bg); color: #2A1410; }
.card::after { content: ""; position: absolute; right: -4.5rem; bottom: -4.5rem; width: 13rem; height: 13rem; border-radius: 50%;
        background: radial-gradient(circle, rgba(255,255,255,0.45) 0 38%, rgba(255,255,255,0) 39% 52%, rgba(255,255,255,0.25) 53% 70%, rgba(255,255,255,0) 71%); }
.card .card__head { display: flex; align-items: center; gap: 0.6rem; position: relative; z-index: 1; }
.card .card__icon { width: 2.3rem; height: 2.3rem; border-radius: 50%; background: var(--accent); display: grid; place-items: center;
        font-size: 1.05rem; flex: none; }
.card .card__label { font-weight: 800; font-size: 1rem; }
.card .card__big { font-family: "Lilita One", sans-serif; font-size: 3.1rem; line-height: 1; color: var(--accent); margin: 0.9rem 0 0.35rem;
        position: relative; z-index: 1; }
.card .card__note { color: #5E4038; font-weight: 600; font-size: 0.95rem; position: relative; z-index: 1; max-width: 30ch; }
.card .card__deco { position: absolute; right: 0.7rem; bottom: 0.7rem; width: 5.2rem; z-index: 1; opacity: 0.95; }
.card--deco .card__note { max-width: calc(100% - 5.8rem); }
/* Edit Listing: three cards of the same height; long words shrink to one line */
.st-key-edit-cards , .st-key-report-cards { margin-bottom: 1.2rem; }
.st-key-insight-cards .card { min-height: 15.5rem; }
[class*="st-key-result-cards"] .card { min-height: 14.6rem; }
.st-key-report-cards .card .card__deco { display: none; }  /* no room for the corner cat in the compact cards */
.st-key-report-cards .card .card__avatar { width: 3.4rem; height: 3.4rem; }
.st-key-edit-cards .card , .st-key-report-cards .card { height: 10.8rem; min-height: 0; padding: 1rem 1.2rem 1.05rem; display: flex; flex-direction: column; container-type: inline-size; }
.st-key-edit-cards .card .card__big , .st-key-report-cards .card .card__big { font-size: clamp(1.4rem, 8.5cqi, 2.3rem); margin: 0.6rem 0 0.3rem; white-space: nowrap; overflow: hidden;
        text-overflow: ellipsis; padding-bottom: 0.1em; }
.st-key-edit-cards .card .card__note , .st-key-report-cards .card .card__note { margin-top: 0.2rem; max-width: 100%; display: -webkit-box; -webkit-line-clamp: 2;
        -webkit-box-orient: vertical; overflow: hidden; }
.card .card__avatar { position: absolute; right: 1rem; top: 1rem; width: 4.6rem; height: 4.6rem; border-radius: 50%; object-fit: cover;
        border: 4px solid #FFFFFF; z-index: 1; box-shadow: 0 8px 16px -8px rgba(0,0,0,0.5); }
.card--lilac  { --bg: #E9DDFC; --accent: #6B3FC4; }
.card--orange { --bg: #FFB066; --accent: #3A0F0B; }
.card--pink   { --bg: #F9CEDB; --accent: #D23668; }
.card--green  { --bg: #D5ECAE; --accent: #4E8A1E; }
.card--yellow { --bg: #FFE7A6; --accent: #C77700; }
.card--orange .card__icon, .card--lilac .card__icon, .card--pink .card__icon, .card--green .card__icon, .card--yellow .card__icon { color: #FFFFFF; }

.card .card__chip { display: inline-block; position: relative; z-index: 1; margin-top: 0.55rem; background: rgba(255,255,255,0.8);
        border-radius: 8px; padding: 0.1rem 0.5rem; font-size: 0.8rem; font-weight: 800; color: #2A1410; }
/* ---------- timeline (longest waiting) ---------- */
.tl { position: relative; padding-left: 1.3rem; }
.tl::before { content: ""; position: absolute; left: 0.35rem; top: 0.4rem; bottom: 0.4rem; width: 2px; background: #EADFF8; border-radius: 2px; }
.tl__item { position: relative; margin-bottom: 0.7rem; }
.tl__item::before { content: ""; position: absolute; left: -1.22rem; top: 0.25rem; width: 0.7rem; height: 0.7rem; border-radius: 50%;
        background: #FFFFFF; border: 2px solid #D9C8F3; }
.tl__item--first::before { background: #6B3FC4; border-color: #6B3FC4; }
.tl__date { font-size: 0.78rem; font-weight: 800; color: #9A8A84; margin-bottom: 0.25rem; }
.tl__card { display: flex; align-items: center; gap: 0.65rem; background: #FAF8F6; border-radius: 14px; padding: 0.45rem 0.6rem; }
.tl__item--first .tl__card { background: #F1E9FD; }
.tl__card--late, .tl__item--first .tl__card--late { background: #FFF3D6; box-shadow: inset 0 0 0 2px #F2B53A; }
.tl__card--late .row__sub { color: #8A5A00; font-weight: 700; white-space: normal; }
.tl__card > div { flex: 1; min-width: 0; }
.tl .tl__card img, .tl .tl__card .row__noimg { width: 2.4rem !important; height: 2.4rem !important; min-height: 2.4rem; max-width: none;
        border-radius: 50%; object-fit: cover; flex: none !important; display: grid; place-items: center; background: #F3E4D6; }
.tl .row__name, .row .row__name { font-weight: 800; color: #2A1410; line-height: 1.2; }
.tl .row__sub, .row .row__sub { font-size: 0.85rem; color: #6B4A40; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
a.row--link { text-decoration: none !important; color: inherit !important; cursor: pointer;
  border: 2px solid transparent; transition: border-color .15s, transform .15s; }
a.row--link:hover { border-color: #F47B20; transform: translateY(-1px); }
a.row--link:focus-visible { outline: 3px solid #F47B20; outline-offset: 2px; }
.row__edit { flex: none; font-size: 0.95rem; opacity: .55; }
a.row--link:hover .row__edit { opacity: 1; }
/* ---------- clickable stat cards: an invisible button covers each card ---------- */
[class*="st-key-kpi-"] { position: relative; gap: 0 !important; }
[class*="st-key-kpi-"] [data-testid="stElementContainer"]:has(.stButton) { position: absolute !important; inset: 0; z-index: 5; margin: 0 !important; }
[class*="st-key-kpi-"] .stButton, [class*="st-key-kpi-"] .stButton button { width: 100% !important; height: 100% !important; }
[class*="st-key-kpi-"] .stButton button { opacity: 0; cursor: pointer; border-radius: 24px !important; }
[class*="st-key-kpi-"] .card { transition: transform 160ms ease, box-shadow 160ms ease; min-height: 14.4rem; }
[class*="st-key-kpi-"]:hover .card { transform: translateY(-3px); box-shadow: 0 14px 24px -16px rgba(58, 15, 11, 0.55); }
[class*="st-key-kpi-"]:has(button:focus-visible) .card { outline: 3px solid #2A1410; outline-offset: 3px; }
@media (prefers-reduced-motion: reduce) { [class*="st-key-kpi-"] .card { transition: none; } [class*="st-key-kpi-"]:hover .card { transform: none; } }
.card .card__toggle { margin-left: auto; width: 1.8rem; height: 1.8rem; border-radius: 50%; display: grid; place-items: center;
        background: rgba(255,255,255,0.8); color: #2A1410; position: relative; z-index: 1; }
.card--open { outline: 3px solid var(--accent); outline-offset: -3px; }
.card--open .card__toggle { background: var(--accent); color: #FFFFFF; }
[class*="st-key-box-pink"]  { background: #FDE7EE; }
[class*="st-key-box-"][class*="-panel"] { animation: panel-in 180ms ease-out; }
@keyframes panel-in { from { opacity: 0; transform: translateY(-6px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { [class*="st-key-box-"][class*="-panel"] { animation: none; } }
.rows { display: grid; gap: 0.55rem; }
.rows--2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.rows .row { margin: 0; background: #FFFFFF; }
@media (max-width: 900px) { .rows--2 { grid-template-columns: 1fr; } }
.mix { margin-bottom: 0.9rem; }
.mix .mix__head { display: flex; align-items: center; gap: 0.6rem; }
.mix .mix__head b { color: #2A1410; }
.mix .mix__pct { margin-left: auto; font-weight: 800; color: #6B4A40; }
.mix .mix__bar { height: 10px; border-radius: 99px; background: rgba(255,255,255,0.8); margin: 0.4rem 0 0.25rem; overflow: hidden; }
.mix .mix__bar div { height: 100%; border-radius: 99px; }
.mix .mix__note { font-size: 0.85rem; color: #6B4A40; font-weight: 600; }
/* the two boxes under the cards share one row height */
[data-testid="stHorizontalBlock"]:has(.st-key-box-white-waiting) { align-items: stretch !important; }
[data-testid="stHorizontalBlock"]:has(.st-key-box-white-waiting) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; }
[data-testid="stHorizontalBlock"]:has(.st-key-box-white-waiting) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > * { flex: 1 1 auto; }
.st-key-box-white-waiting, .st-key-box-white-activity { height: 100% !important; min-height: 0 !important; }
.st-key-box-white-bands, .st-key-box-white-confusion { height: 27rem !important; min-height: 27rem !important; }
/* ---------- About page ---------- */
.ab-hero { display: flex; align-items: center; gap: 2rem; background: #FFF6EA; border-radius: 28px; padding: 2rem 2.4rem; margin-bottom: 1.4rem; }
.ab-hero__text { flex: 1; min-width: 0; }
.ab-hero__text h1 { margin: 0 0 0.6rem !important; padding: 0 !important; }
.ab-hero__text .lede { margin: 0 0 1.3rem; max-width: none; }
.ab-hero__logo { width: 12rem; flex: none; transform: rotate(-4deg); margin-right: 1rem; }
.ab-stats { display: flex; gap: 0.8rem; flex-wrap: wrap; }
.ab-stats div { background: #FFFFFF; border-radius: 16px; padding: 0.7rem 1rem; min-width: 9rem; }
.ab-stats b { display: block; font-family: "Lilita One", sans-serif; font-weight: 400; font-size: 1.9rem; color: #F7731C; line-height: 1; }
.ab-stats span { font-size: 0.85rem; font-weight: 700; color: #6B4A40; }
.ab-two { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem; }
.ab-panel { border-radius: 22px; padding: 1.3rem 1.4rem; position: relative; }
.ab-panel h3 { margin: 0.5rem 0 0.4rem !important; padding: 0 !important; font-size: 1.3rem !important; }
.ab-panel p { margin: 0; color: #4A2E27; line-height: 1.55; }
.ab-list { margin: 0; padding-left: 1.1rem; color: #4A2E27; line-height: 1.5; }
.ab-list li { margin: 0 0 0.45rem; }
.ab-list li:last-child { margin-bottom: 0; }
.ab-panel__icon { width: 2.6rem; height: 2.6rem; border-radius: 50%; background: rgba(255,255,255,0.8); display: grid; place-items: center; font-size: 1.3rem; }
.ab-panel--pink { background: #FDE7EE; } .ab-panel--green { background: #E6F3CF; }
.ab-panel--yellow { background: #FFF1C9; } .ab-panel--lilac { background: #F1E9FD; }
.ab-h2 { font-family: "Nunito", sans-serif !important; font-weight: 800 !important; font-size: 1.7rem !important; color: #2A1410 !important;
    margin: 1.6rem 0 0.8rem !important; padding: 0 !important; }
.ab-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; counter-reset: step; }
.ab-step { background: #FFFFFF; border: 2px solid #F1ECE8; border-radius: 22px; padding: 1.2rem 1.3rem; position: relative; }
.ab-step__n { display: grid; place-items: center; width: 2.4rem; height: 2.4rem; border-radius: 50%; background: #F7731C; color: #FFFFFF;
    font-family: "Lilita One", sans-serif; font-size: 1.3rem; }
.ab-step h4 { margin: 0.7rem 0 0.35rem !important; padding: 0 !important; font-weight: 800 !important; color: #2A1410 !important; }
.ab-step p { margin: 0; color: #5E4038; line-height: 1.5; font-size: 0.95rem; }
.ab-src { background: #FAF8F6; border-radius: 22px; padding: 1.2rem 1.3rem; }
.ab-src__tag { display: inline-block; background: #20BEFF; color: #FFFFFF; font-weight: 800; font-size: 0.75rem; border-radius: 999px; padding: 0.1rem 0.6rem; }
.ab-src h4 { margin: 0.55rem 0 0.35rem !important; padding: 0 !important; font-weight: 800 !important; color: #2A1410 !important; }
.ab-src p { margin: 0; color: #5E4038; line-height: 1.5; font-size: 0.95rem; }
.ab-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.2rem 0 0.9rem; }
.ab-chips span { background: #FFF1E6; color: #C2560F; font-weight: 800; font-size: 0.85rem; border-radius: 999px; padding: 0.3rem 0.8rem; }
.ab-note { color: #5E4038; margin: 0 0 1rem; }
.ab-team { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.2rem; margin-bottom: 1rem; }
.tm { position: relative; overflow: hidden; border-radius: 24px; padding: 2.2rem 1.2rem 1.8rem; text-align: center; background: var(--bg); }
.tm--lilac { --bg: #E9DDFC; --accent: #6B3FC4; } .tm--orange { --bg: #FFD2A3; --accent: #C2560F; }
.tm::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 6rem; background: var(--accent); opacity: 0.9; }
.tm .tm__photo { position: relative; width: 9rem; height: 9rem; border-radius: 50%; object-fit: cover; border: 5px solid #FFFFFF;
    margin: 0.4rem auto 0.8rem; display: block; box-shadow: 0 10px 20px -12px rgba(0,0,0,0.6); }
.tm .tm__photo--initials { display: grid; place-items: center; background: #FFFFFF; color: var(--accent);
    font-family: "Lilita One", sans-serif; font-size: 2.8rem; }
.tm .tm__name { font-weight: 800; font-size: 1.35rem; margin-top: 0.5rem; color: #2A1410; position: relative; }
.tm .tm__role { font-weight: 700; font-size: 0.9rem; color: #6B4A40; position: relative; }
.tm .tm__paw { position: absolute; right: -0.6rem; bottom: -0.4rem; width: 6rem; opacity: 0.18; transform: rotate(-12deg); }
@media (max-width: 900px) { .ab-hero { flex-direction: column; text-align: left; } .ab-two, .ab-steps, .ab-team { grid-template-columns: 1fr; } }
.desc-tips { background: #FFF6EA; border-radius: 18px; padding: 0.9rem 1.1rem; font-size: 0.92rem; color: #5E4038; }
.desc-tips b { color: #2A1410; }
.desc-tips ul { margin: 0.35rem 0 0; padding-left: 1.1rem; }
.desc-tips li { margin: 0.15rem 0; }
/* ---------- hide the "Press Enter to submit form" hint: it overlaps the value in narrow number boxes */
[data-testid="InputInstructions"] { display: none !important; }
/* ---------- insights section headings */
.sec { display: flex; align-items: center; gap: 0.8rem; margin: 2.2rem 0 0.9rem; }
.sec__icon { width: 2.6rem; height: 2.6rem; border-radius: 50%; display: grid; place-items: center; font-size: 1.25rem; flex: none; }
.sec__icon--yellow { background: #FFE7A6; } .sec__icon--orange { background: #FFD2A3; }
.sec__icon--lilac { background: #E9DDFC; } .sec__icon--pink { background: #F9CEDB; }
h2.sec__title { font-size: 1.55rem !important; margin: 0 !important; padding: 0 !important; line-height: 1.2 !important; }
.sec__sub { margin: 0.1rem 0 0; color: #6B4A40; font-size: 0.95rem; }
/* ---------- pastel boxes around Streamlit widgets: st.container(key="box-COLOUR-name") ---------- */
[class*="st-key-box-"] { border-radius: 24px; padding: 1.2rem 1.4rem 1.3rem; }
[class*="st-key-box-white"]  { background: #FFFFFF; border: 2px solid #F1ECE8; }
[class*="st-key-box-cream"]  { background: #FAF8F6; }
[class*="st-key-box-yellow"] { background: #FFF1C9; }
[class*="st-key-box-lilac"]  { background: #F1E9FD; }
[class*="st-key-box-green"]  { background: #E6F3CF; }
[class*="st-key-box-orange"] { background: #FFD2A3; }
[class*="st-key-box-"] h3 { margin-top: 0 !important; padding-top: 0 !important; }

/* ---------- list rows (needs attention) ---------- */
.row { display: flex; align-items: center; gap: 0.8rem; background: rgba(255,255,255,0.75); border-radius: 18px; padding: 0.55rem 0.7rem;
       margin-bottom: 0.55rem; }
.row:first-child { background: #FFFFFF; }
.row img, .row .row__noimg { width: 2.8rem; height: 2.8rem; border-radius: 50%; object-fit: cover; flex: none; background: #F3E4D6;
       display: grid; place-items: center; }
.row .row__text { flex: 1; min-width: 0; }
.row .row__name { font-weight: 800; color: #2A1410; }
.row .row__sub { font-size: 0.85rem; color: #6B4A40; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pill { display: inline-block; border-radius: 999px; padding: 0.25rem 0.75rem; font-weight: 800; font-size: 0.85rem; white-space: nowrap;
        color: #FFFFFF; background: var(--pill, #3A0F0B); }
.pill--soft { color: var(--pill); background: color-mix(in srgb, var(--pill) 14%, white); }
.photo-card img { border-radius: 18px; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 1.2rem !important; }
  h1 { font-size: 2.2rem !important; }
}
</style>
"""


def no_parens(text):
    """'ConvNeXt-Tiny (8 tags) + TTA' -> 'ConvNeXt-Tiny, 8 tags + TTA': the app writes no brackets."""
    text = re.sub(r"\s*\(([^()]*)\)", r", \1", str(text or ""))
    return re.sub(r",\s*,", ",", text).strip(" ,")


def page_header(title, lede=None):
    st.markdown(f"# {title}")
    if lede:
        st.markdown(f'<p class="lede">{lede}</p>', unsafe_allow_html=True)


CHEVRON_DOWN = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
CHEVRON_UP = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M6 15l6-6 6 6" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'


def card(colour, icon, label, big, note="", deco=None, avatar=None, chip=None, toggle=None):
    """A pastel stat card. deco: image file in static/ for the corner; avatar: data URI of a photo."""
    extra = ""
    if avatar:
        extra = f'<img class="card__avatar" src="{avatar}" alt="">'
    elif deco:
        extra = f'<img class="card__deco" src="app/static/{deco}" alt="">'
    arrow = f'<span class="card__toggle">{CHEVRON_UP if toggle == "open" else CHEVRON_DOWN}</span>' if toggle else ""
    state = " card--open" if toggle == "open" else ""
    st.markdown(f'<div class="card card--{colour}{" card--deco" if deco and not avatar else ""}{state}"><div class="card__head"><div class="card__icon">{icon}</div>'
                f'<div class="card__label">{label}</div>{arrow}</div><div class="card__big">{big}</div>'
                f'<div class="card__note">{note}</div>'
                f'{f"<span class=card__chip>{chip}</span>" if chip else ""}{extra}</div>', unsafe_allow_html=True)


def image_uri(image, size=240):
    import io
    im = image.copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_resource(show_spinner="Loading the models, first time only...")
def get_models():
    return core.Models()


def show_figure(name, caption=None):
    path = FIG / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"(figure {name} not found - run the scripts that create it)")


def show_figures_same_size(names):
    """Show figures side by side at the same height. Empty margins are trimmed, then each column gets a width
    in proportion to its chart's shape, so every chart fills its column and they line up top and bottom."""
    from PIL import Image, ImageChops
    paths = [FIG / n for n in names]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        st.caption(f"(figure {', '.join(missing)} not found - run the scripts that create it)")
        return
    images = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        bg = Image.new("RGB", im.size, im.getpixel((2, 2)))
        box = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 12 else 0).getbbox()
        images.append(im.crop(box) if box else im)
    for col, im in zip(st.columns([im.width / im.height for im in images], gap="large"), images):
        col.image(im, width="stretch")


def show_report(name, title):
    path = REPORTS / name
    if path.exists():
        with st.expander(title):
            st.markdown(path.read_text(encoding="utf-8"))


# ===================================================================== Listing Checker
def listing_checker():
    models = get_models()
    choices = core.form_choices(models)
    page_header("Check a listing before you post it",
                "Add the cat's photos and details. You'll get a risk score, a check of every photo, and the changes "
                "most likely to help the cat find a home sooner.")

    with st.form("listing"):
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.subheader("Photos")
            files = st.file_uploader("Upload up to 10 photos. The first one is the main photo.",
                                     type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
            st.subheader("Description")
            description = st.text_area("Listing description", height=201,
                                       placeholder="Personality, habits, health, what kind of home suits this cat...")
            st.markdown(
                '<div class="desc-tips"><b>What helps a description</b>'
                '<ul><li>Personality and habits: playful, shy, lap cat, good with kids or other pets</li>'
                '<li>Health and care: vaccinations, sterilisation, any special needs</li>'
                '<li>The right home: indoor only, quiet house, experienced owner</li></ul></div>',
                unsafe_allow_html=True)
        with right:
            st.subheader("About the cat")
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Name", placeholder="e.g. Milo")
            years = c2.number_input("Age: years", 0, 25, 0)
            months = c3.number_input("Age: months", 0, 11, 3)
            c1, c2, c3 = st.columns(3)
            gender = c1.selectbox("Gender", list(GENDER))
            breed = c2.selectbox("Breed", choices["breeds"])
            colors = c3.multiselect("Colours, up to 3", choices["colors"], max_selections=3, placeholder="Choose")
            c1, c2, c3 = st.columns(3)
            fur = c1.selectbox("Fur length", list(FUR))
            size = c2.selectbox("Size when grown", list(SIZE), index=1)
            health = c3.selectbox("Health", list(HEALTH))
            c1, c2, c3 = st.columns(3)
            vaccinated = c1.radio("Vaccinated", list(YES_NO), horizontal=True)
            dewormed = c2.radio("Dewormed", list(YES_NO), horizontal=True)
            sterilized = c3.radio("Sterilised", list(YES_NO), index=1, horizontal=True)
            st.subheader("About the listing")
            c1, c2 = st.columns(2)
            quantity = c1.number_input("Cats in this listing", 1, 20, 1,
                                       help="How many cats this one post is for. Posts for a group of cats, "
                                            "such as a litter, are adopted differently from single cats.")
            fee = c2.number_input("Adoption fee in ₱", 0, 45000, 0, step=100,
                                  help="The fee you ask the adopter to pay.")
            videos = 0  # the current model gives videos no weight, so the field is not shown
            if models.uses_state:  # only the Malaysia-trained model needs a Malaysian state
                c1, c2 = st.columns(2)
                state = c1.selectbox("State", choices["states"])
            else:
                c2, state = st, choices["states"][0]  # not used by the model; a fixed placeholder
            rescuer = c2.number_input("Pets you've rehomed before", 1, 500, 1,
                                     help="How many pets you have put up for adoption so far, including this one.")
        submitted = st.form_submit_button("Check my listing", type="primary", width="stretch")

    if submitted:
        if len(files or []) > 10:
            st.warning("Only the first 10 photos are checked.")
        form = {"name": name, "description": description, "breed": breed, "gender": GENDER[gender],
                "age_months": int(years * 12 + months), "colors": colors or ["Unknown"], "fur_length": FUR[fur],
                "maturity_size": SIZE[size], "health": HEALTH[health], "vaccinated": YES_NO[vaccinated],
                "dewormed": YES_NO[dewormed], "sterilized": YES_NO[sterilized], "quantity": int(quantity),
                "fee": pesos_to_ringgit(fee), "videos": int(videos), "state": state, "rescuer_listings": int(rescuer)}
        with st.spinner("Checking photos and estimating adoption risk..."):
            try:
                photos = [core.open_image(f) for f in (files or [])[:10]]
            except Exception:
                st.error("One of the files could not be opened as a photo. Please upload JPG or PNG images.")
                return
            probs = models.check_photos(photos) if photos else None
            listing = core.build_listing(models, form, photos, probs)
            result = core.assess(models, listing)
            _, helpful = core.what_if(models, listing, form, len(photos))
        st.session_state["check_count"] = st.session_state.get("check_count", 0) + 1
        st.session_state["check"] = {"id": st.session_state.get("check_count", 0) + 1, "form": form, "photos": photos, "probs": probs, "listing": listing,
                                     "result": result, "helpful": helpful, "saved": False}
    check = st.session_state.get("check")
    if not check:
        return
    show_report_card(models, check)


def show_report_card(models, check):
    form, photos, probs, listing = check["form"], check["photos"], check["probs"], check["listing"]
    result, helpful = check["result"], check["helpful"]
    avg = float((models.reference[core.T] == 4).mean())
    name = form["name"].strip() or "This cat"
    st.markdown(f"## Report card for {html.escape(name)}")
    st.caption(f"{age_text(form['age_months'], long=True)} old, {form['breed']}")

    band = result["band"]
    c1, c2, c3 = st.container(key="report-cards").columns(3, gap="medium")
    with c1:
        card(BAND_CARD[band], BAND_ICON[band], band, f"{result['risk']:.2%}",
             f"The chance this cat is still waiting after 100 days. The average cat: {avg:.2%}.",
             avatar=image_uri(photos[0]) if photos else None, deco=None if photos else "nyantag_icon.png")
    with c2:
        if photos:
            issues = core.photo_issues(models, probs.iloc[0])
            total = len([t for t in core.MAIN_PHOTO_CHECKS if t in models.photo.thresholds])
            card("lilac", "📸", "Main photo checks", f"{total - len(issues)}/{total}",
                 ("To fix: " + ", ".join(issues).lower() + ".") if issues else "Every main check passed.")
        else:
            card("lilac", "📸", "Photos", "None", "Listings without photos wait much longer. Add at least one.")
    with c3:
        checklist = core.listing_checklist(listing, form, len(photos))
        missing = [t for ok, t in checklist if not ok]
        card("orange", "📝", "Listing details", f"{sum(ok for ok, _ in checklist)}/{len(checklist)}",
             ("Missing: " + "; ".join(missing).lower() + ".") if missing else "Everything is in place.")

    st.write("")
    left, right = st.columns([1.15, 1], gap="medium")
    with left, st.container(key="box-yellow-fixes"):
        st.markdown("### What could help")
        if not photos:
            st.error("**Add photos.** This is the most important fix.")
        if helpful:
            st.caption("Tick the changes you could make. Each number is the change on its own.")
            chosen = []
            for i, (label, delta, updates) in enumerate(helpful):
                if st.checkbox(f"{label}: {delta * 100:+.0f} point{'' if round(abs(delta * 100)) == 1 else 's'}", value=i < 2, key=f"fix_{check['id']}_{i}"):
                    chosen.append(updates)
            after = float(models.risk(core.apply_changes(listing, chosen))[0]) if chosen else result["risk"]
        else:
            after = result["risk"]
            st.success("None of the changes NyanTag can test would lower the risk much: more photos, fee, vet care, name "
                       "or description length.")
        if len(form["description"].split()) < 20:
            st.markdown("💡 Describe the cat's **personality and habits**: detail builds adopters' trust.")
    with right, st.container(key="box-green-compare"):
        st.markdown("### Before and after")
        compare = pd.DataFrame({"Listing": ["Now", "After changes"],
                                "Chance in %": [round(result["risk"] * 100), round(after * 100)]})
        st.altair_chart(hbar(compare, "Listing", "Chance in %",
                             colors=[BAND_COLOR[band], BAND_COLOR[models.band(after)]], suffix="%"), width="stretch")
        after_band = models.band(after)
        st.markdown(f'<span class="pill" style="--pill:{BAND_COLOR[band]}">{BAND_ICON[band]} {result["risk"]:.2%} now</span> '
                    f'&nbsp;to&nbsp; <span class="pill" style="--pill:{BAND_COLOR[after_band]}">{BAND_ICON[after_band]} '
                    f'{after:.2%} after</span>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([1, 2])
    if check.get("edited"):
        c1.success("Changes saved to My Listings")
        c2.page_link(PAGE_LISTINGS, label="Open My Listings", icon="📋")
    elif check["saved"]:
        c1.success("Saved to My Listings")
        c2.page_link(PAGE_LISTINGS, label="Open My Listings", icon="📋")
    elif c1.button("Save to my listings", type="primary", width="stretch"):
        storage.add_listing(storage.record_from_check(models, form, listing, photos, probs, result, helpful, form["name"]))
        check["saved"] = True
        st.rerun()

    if photos:
        st.markdown("### Photo check")
        st.caption("✅ looks good, ⚠️ worth fixing, 💡 a gentle suggestion from the less certain checks such as blur")
        for start in range(0, len(photos), 3):
            cols = st.columns(3, gap="medium")
            for i, col in zip(range(start, min(start + 3, len(photos))), cols):
                with col, st.container(key=f"box-cream-photo-{check['id']}-{i}"):
                    st.image(photos[i], width="stretch", caption="Main photo" if i == 0 else f"Photo {i + 1}")
                    for status, text in core.photo_feedback(models, probs.iloc[i]):
                        st.markdown(f"{STATUS_ICON[status]} {text}")
    if result["speed_probs"]:
        with st.expander("How long might adoption take?"):
            chart = pd.DataFrame({"Time to adoption": list(result["speed_probs"]),
                                  "Chance in %": [round(v * 100) for v in result["speed_probs"].values()]})
            st.altair_chart(hbar(chart, "Time to adoption", "Chance in %", suffix="%"), width="stretch")
            st.caption("Estimated from similar past listings: a guide, not a guarantee.")
    st.caption("NyanTag estimates risk from 6,860 past cat listings on PetFinder.my in Malaysia. It cannot see "
               "everything that affects adoption, so treat the result as a guide.")


# ========================================================================== My Listings
def age_text(months, long=False):
    years, rest = divmod(int(months), 12)
    if long:
        parts = [f"{years} year{'s' * (years != 1)}" if years else "", f"{rest} month{'s' * (rest != 1)}" if rest else ""]
        return " ".join(x for x in parts if x) or "Under 1 month"
    if not years:
        return f"{rest} mo"
    return f"{years} yr" + (f" {rest} mo" if rest else "")


def data_uri(blob):
    return "data:image/jpeg;base64," + base64.b64encode(blob).decode() if blob is not None else None


def greeting():
    from datetime import datetime
    hour = datetime.now().hour
    return "Good morning!" if hour < 12 else ("Good afternoon!" if hour < 18 else "Good evening!")


def refresh_listings(models):
    """The model or the data was rebuilt since the listings were scored: re-score them all once."""
    if storage.needs_refresh():
        text = "The model was updated: re-checking your listings with it, one time only..."
        bar = st.progress(0.0, text=text)
        storage.refresh_for_model(models, progress=lambda f: bar.progress(f, text=text))
        bar.empty()


def my_listings():
    models = get_models()
    if not storage.has_demo():
        bar = st.progress(0.0, text="Preparing 30 demo cats, first time only...")
        storage.build_demo(models, progress=lambda f: bar.progress(f, text="Preparing 30 demo cats, first time only..."))
        bar.empty()
    refresh_listings(models)
    df = storage.load_listings()
    listed = df[df["status"] == "Listed"]
    head, search_col = st.columns([2.2, 1], vertical_alignment="bottom")
    with head:
        page_header(greeting(), f"Here's how your {len(listed)} listed cats are doing, highest risk first.")
    with search_col:
        query = st.text_input("Search", placeholder="🔍  Search a cat by name and press Enter", label_visibility="collapsed")
    if df.empty:
        st.info("No listings yet. Check a cat in the Listing Checker and press **Save to my listings**.")
        st.page_link(PAGE_CHECKER, label="Check a new cat", icon="🐱")
        return
    if query.strip():  # show the matching cats right under the search box
        found = df[df["name"].str.contains(query.strip(), case=False, regex=False)].sort_values("risk", ascending=False)
        with st.container(key="box-white-search"):
            st.markdown(f"### Search results for “{html.escape(query.strip())}”: {len(found)}")
            if found.empty:
                st.markdown("No cat with that name. Check the spelling, or clear the search box to see everyone.")
            else:
                cat_rows(found, lambda r: (f"Waiting {r['days_listed']} days" if r["status"] == "Listed"
                                           else f"{r['status']} on {r['adopted_on'] or '-'}"),
                         lambda r: f'<span class="pill pill--soft" style="--pill:{BAND_COLOR[r["band"]]}">'
                                   f'{BAND_ICON[r["band"]]} {r["risk"]:.2%}</span>', editable=True)
                st.caption("Click a listed cat to edit it.")
    week_ago = (date.today() - timedelta(days=7)).isoformat()
    month_ago = (date.today() - timedelta(days=30)).isoformat()
    adopted_on = df["adopted_on"].fillna("")
    recent = df[(df["status"] == "Adopted") & (adopted_on >= month_ago)]
    adopted_week = int(((df["status"] == "Adopted") & (adopted_on >= week_ago)).sum())
    new_week = int((listed["listed_on"] >= week_ago).sum())
    counts = {b: int((listed["band"] == b).sum()) for b in core.BANDS}
    with_photo = listed[listed["n_photos"] > 0]
    issues = pd.Series([i for lst in listed["photo_issues"] for i in lst]).value_counts()

    # ---- stat cards: each one opens a detail panel underneath (one at a time)
    open_panel = st.session_state.get("open_panel")
    high = listed[listed["band"] == "High risk"].sort_values("risk", ascending=False)
    avg_checks = with_photo["photo_checks_passed"].mean() if len(with_photo) else 0
    total_checks = int(with_photo["photo_checks_total"].max()) if len(with_photo) else 6
    no_photo = int((listed["n_photos"] == 0).sum())
    share = counts["High risk"] / max(len(listed), 1)
    cards = [
        ("listed", "lilac", "🐱", "Cats listed", len(listed),
         f"{counts['Medium risk']} at medium risk, {counts['Low risk']} at low risk.",
         f"+{new_week} listed this week", "nyantag_icon.png", "Show the risk mix"),
        ("high", "pink", "🚨", "High risk", counts["High risk"], "Cats likely to wait over 100 days.",
         f"{share:.2%} of listed cats", None, "Show the high-risk cats"),
        ("adopted", "green", "🏡", "Adopted", len(recent), "Cats adopted in the last 30 days.",
         f"+{adopted_week} adopted this week", None, "Show the adopted cats"),
        ("photos", "orange", "📸", "Photo checks", f"{avg_checks:.1f}/{total_checks}",
         f"Most common problem: {issues.index[0].lower()}." if len(issues) else "Checks passed per main photo, on average.",
         f"{no_photo} cat{'' if no_photo == 1 else 's'} without photos", None, "Show the photo issues"),
    ]
    for col, (name, colour, icon, label, big, note, chip, deco, action) in zip(st.columns(4, gap="medium"), cards):
        with col, st.container(key=f"kpi-{name}"):
            card(colour, icon, label, big, note, deco=deco, chip=chip, toggle="open" if open_panel == name else "closed")
            st.button(action, key=f"kpibtn-{name}", on_click=toggle_panel, args=(name,), width="stretch")

    if open_panel:
        colour = {"listed": "lilac", "high": "pink", "adopted": "green", "photos": "orange"}[open_panel]
        st.write("")
        with st.container(key=f"box-{colour}-panel"):
            if open_panel == "listed":
                panel_risk_mix(counts, len(listed))
            elif open_panel == "high":
                panel_high_risk(high)
            elif open_panel == "adopted":
                panel_adopted(recent)
            else:
                panel_photo_issues(issues, listed)
            st.button("Close", key="panel-close", on_click=toggle_panel, args=(open_panel,), icon=":material/expand_less:")

    # ---- longest waiting and listing activity
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="box-white-waiting"):
        st.markdown("### Longest waiting")
        st.caption("Risk is estimated on the day a cat is listed. ⏰ marks low-risk cats listed over 30 days and "
                   "medium-risk cats listed over 60 days, which most similar cats are not: review these listings.")
        longest = listed.sort_values("days_listed", ascending=False).head(4)
        items = []
        for i, (_, r) in enumerate(longest.iterrows()):
            when = date.fromisoformat(r["listed_on"]).strftime("%d %b")
            late = core.longer_than_expected(r["band"], r["days_listed"])
            wait = (f'{r["days_listed"]} days waiting, ⏰ longer than expected' if late
                    else f'{r["days_listed"]} days waiting')
            items.append(f'<div class="tl__item{" tl__item--first" if i == 0 else ""}"><div class="tl__date">Listed {when}</div>'
                         f'<div class="tl__card{" tl__card--late" if late else ""}">{avatar_html(r, small=True)}'
                         f'<div><div class="row__name">{html.escape(r["name"])}</div>'
                         f'<div class="row__sub">{wait}</div></div>'
                         f'<span class="pill pill--soft" style="--pill:{BAND_COLOR[r["band"]]}">{BAND_ICON[r["band"]]} {r["risk"]:.2%}</span>'
                         f'</div></div>')
        st.markdown(f'<div class="tl">{"".join(items)}</div>', unsafe_allow_html=True)
    with right, st.container(key="box-white-activity"):
        st.markdown("### Listing activity")
        st.caption("New listings per day, last 8 weeks. Darker means more cats listed.")
        st.altair_chart(activity_heatmap(df), width="stretch")

    # ---- table with filters and actions
    st.write("")
    with st.container(key="box-white-table"):
        st.markdown("### All listings")
        f1, f2, f4 = st.columns([1.4, 1.2, 0.8], vertical_alignment="bottom")
        bands = f1.multiselect("Risk", core.BANDS[::-1], default=core.BANDS[::-1])
        status = f2.multiselect("Status", ["Listed", "Adopted"], default=["Listed", "Adopted"])
        f4.page_link(PAGE_CHECKER, label="Check a new cat", icon="➕")
        view = df[df["band"].isin(bands) & df["status"].isin(status)]
        if query.strip():
            view = view[view["name"].str.contains(query.strip(), case=False, regex=False)]
            st.caption(f"{len(view)} cat{'' if len(view) == 1 else 's'} matching “{query.strip()}”")
        table = pd.DataFrame({
            "Photo": view["thumbnail"].map(data_uri), "Name": view["name"], "Age": view["age_months"].map(age_text),
            "Risk": view["band"].map(lambda b: f"{BAND_ICON[b]} {b}"), "Chance 100+ days": (view["risk"] * 100).round(2),
            "Photo checks": view.apply(lambda r: f"{r.photo_checks_passed}/{r.photo_checks_total}" if r.n_photos else "no photo", axis=1),
            "Days listed": view["days_listed"],
            "Wait": view.apply(lambda r: "⏰ Longer than expected" if r["status"] == "Listed"
                               and core.longer_than_expected(r["band"], r["days_listed"]) else "", axis=1),
            "Status": view["status"], "Top fix": view["top_fix"].fillna("-"),
            "Actual outcome": view["actual_outcome"].fillna(""),
        })
        event = st.dataframe(
            table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", row_height=56,
            column_config={"Photo": st.column_config.ImageColumn("Photo", width="small"),
                           "Chance 100+ days": st.column_config.ProgressColumn("Chance 100+ days", min_value=0, max_value=100,
                                                                              format="%.2f%%", color="#F7731C"),
                           "Top fix": st.column_config.TextColumn("Top fix", width="large"),
                           "Actual outcome": st.column_config.TextColumn(
                               "Actual outcome", help="For past listings from the dataset, how long the cat really waited")})
        rows = event.selection.rows if event and event.selection else []
        if rows:
            r = view.iloc[rows[0]]
            a, b, c = st.columns([2, 1, 1], vertical_alignment="center")
            a.markdown(f"Selected: **{r['name']}**, {r['status'].lower()}")
            if r["status"] == "Listed":
                if b.button("Mark as adopted 🎉", width="stretch", type="primary"):
                    storage.mark_adopted(int(r["id"]))
                    st.rerun()
            elif b.button("Mark as listed again", width="stretch"):
                storage.mark_listed(int(r["id"]))
                st.rerun()
            if c.button("Remove", width="stretch"):
                storage.remove(int(r["id"]))
                st.rerun()
        else:
            st.caption("Select a row to mark the cat as adopted or remove it.")


def toggle_panel(name):
    st.session_state["open_panel"] = None if st.session_state.get("open_panel") == name else name


def cat_rows(frame, sub, pill=None, columns=2, editable=False):
    """Rows of cats (avatar, name, subtitle, optional pill) laid out in a grid.
    editable=True turns each listed cat's row into a link to its Edit Listing page."""
    rows = []
    for _, r in frame.iterrows():
        right = pill(r) if pill else ""
        inner = (f'{avatar_html(r)}<div class="row__text"><div class="row__name">{html.escape(r["name"])}</div>'
                 f'<div class="row__sub">{html.escape(sub(r))}</div></div>{right}')
        if editable and r.get("status", "Listed") == "Listed":
            visitor = f"&v={st.session_state['visitor']}" if st.session_state.get("visitor") else ""
            rows.append(f'<a class="row row--link" href="edit?id={int(r["id"])}{visitor}" target="_self" '
                        f'title="Edit {html.escape(r["name"])}">{inner}<span class="row__edit">✏️</span></a>')
        else:
            rows.append(f'<div class="row">{inner}</div>')
    st.markdown(f'<div class="rows rows--{columns}">{"".join(rows)}</div>', unsafe_allow_html=True)


def panel_risk_mix(counts, total):
    st.markdown("### Risk mix of your listed cats")
    left, right = st.columns([1, 1.4], gap="large", vertical_alignment="center")
    with left:
        st.altair_chart(donut(counts, total), width="stretch")
    with right:
        what = {"High risk": "most likely to wait over 100 days; fix these first",
                "Medium risk": "could go either way; small fixes help",
                "Low risk": "likely to be adopted within a month"}
        rows = []
        for b in core.BANDS[::-1]:
            pct = counts[b] / max(total, 1)
            rows.append(f'<div class="mix"><div class="mix__head"><span class="pill pill--soft" style="--pill:{BAND_COLOR[b]}">'
                        f'{BAND_ICON[b]} {b}</span><b>{counts[b]} cats</b><span class="mix__pct">{pct:.2%}</span></div>'
                        f'<div class="mix__bar"><div style="width:{pct * 100:.0f}%;background:{BAND_COLOR[b]}"></div></div>'
                        f'<div class="mix__note">{what[b]}</div></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)


def panel_high_risk(high):
    st.markdown(f"### High-risk cats: {len(high)}")
    if high.empty:
        st.markdown("No listed cats are high risk right now. 🎉")
        return
    st.caption("Highest risk first. The pill shows the change that lowers each cat's risk the most. "
               "Click a cat to edit its listing.")
    cat_rows(high, lambda r: f"{r['risk']:.2%} risk, listed {r['days_listed']} days",
             lambda r: f'<span class="pill">{html.escape(short_fix(r["top_fix"]) if r["top_fix"] else "Review listing")}</span>',
             editable=True)


def panel_adopted(recent):
    st.markdown(f"### Adopted in the last 30 days: {len(recent)}")
    if recent.empty:
        st.markdown("No adoptions recorded yet. When a cat finds a home, select it in **All listings** and press "
                    "**Mark as adopted**.")
        return
    cat_rows(recent.sort_values("adopted_on", ascending=False),
             lambda r: f"adopted {date.fromisoformat(r['adopted_on']).strftime('%d %b')}, after {r['days_listed']} days",
             lambda r: '<span class="pill" style="--pill:#4E8A1E">🏡 Home</span>')


def panel_photo_issues(issues, listed):
    st.markdown("### Photo issues")
    if issues.empty:
        st.markdown("No photo issues among listed cats. 🎉")
        return
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.caption("How many listed cats have each problem in their main photo.")
        data = issues.head(6).rename_axis("Issue").reset_index(name="Cats")
        st.altair_chart(hbar(data, "Issue", "Cats", colors=[ORANGE] * len(data)), width="stretch")
    with right:
        st.caption("Cats whose photos need the most work: retake these first.")
        worst = listed.assign(n_issues=listed["photo_issues"].map(len)).query("n_issues > 0") \
                      .sort_values(["n_issues", "risk"], ascending=False).head(5)
        cat_rows(worst, lambda r: ", ".join(r["photo_issues"]).lower(),
                 lambda r: f'<span class="pill pill--soft" style="--pill:#C2560F">{r["n_issues"]} to fix</span>', columns=1)


def avatar_html(r, small=False):
    cls = ' class="tl__avatar"' if small else ""
    if r["thumbnail"] is not None:
        return f'<img{cls} src="{data_uri(r["thumbnail"])}" alt="">'
    return f'<div class="row__noimg{" tl__avatar" if small else ""}">📷</div>'


def donut(counts, total):
    """Risk mix as a ring with the total in the middle."""
    import altair as alt
    data = pd.DataFrame({"Band": core.BANDS[::-1], "Cats": [counts[b] for b in core.BANDS[::-1]]})
    ring = alt.Chart(data).mark_arc(innerRadius=58, outerRadius=88, cornerRadius=6, padAngle=0.03).encode(
        theta=alt.Theta("Cats:Q", stack=True), order=alt.Order("Band:N", sort="descending"),
        color=alt.Color("Band:N", scale=alt.Scale(domain=list(data["Band"]), range=[BAND_COLOR[b] for b in data["Band"]]),
                        legend=None), tooltip=["Band", "Cats"])
    centre = pd.DataFrame({"t": [str(total)], "s": ["cats listed"]})
    big = alt.Chart(centre).mark_text(font="Lilita One", fontSize=34, color="#2A1410", dy=-8).encode(text="t:N")
    small = alt.Chart(centre).mark_text(font="Nunito", fontSize=12, fontWeight=700, color="#6B4A40", dy=18).encode(text="s:N")
    return (ring + big + small).properties(height=200, background="transparent").configure_view(stroke=None)


def activity_heatmap(df, weeks=8):
    """Calendar grid (weeks x weekdays) of new listings per day."""
    import altair as alt
    end = date.today()
    start = end - timedelta(days=end.weekday() + 7 * (weeks - 1))
    days = pd.date_range(start, end, freq="D")
    counts = pd.to_datetime(df["listed_on"]).dt.normalize().value_counts()
    grid = pd.DataFrame({"day": days})
    grid["New listings"] = grid["day"].map(counts).fillna(0).astype(int)
    grid["Week of"] = (grid["day"] - pd.to_timedelta(grid["day"].dt.weekday, unit="D")).dt.strftime("%d %b")
    grid["Weekday"] = grid["day"].dt.strftime("%a")
    grid["Date"] = grid["day"].dt.strftime("%d %b %Y")
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weeks_order = list(dict.fromkeys(grid["Week of"]))
    top = max(int(grid["New listings"].max()), 1)
    return alt.Chart(grid).mark_rect(cornerRadius=6, stroke="#FFFFFF", strokeWidth=4).encode(
        x=alt.X("Week of:N", sort=weeks_order, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False, labelFontSize=11,
                                                                          labelFont="Nunito", labelFontWeight=700,
                                                                          labelColor="#6B4A40", domain=False, ticks=False)),
        y=alt.Y("Weekday:N", sort=order, title=None, axis=alt.Axis(labelFont="Nunito", labelFontWeight=700, labelColor="#6B4A40",
                                                                    domain=False, ticks=False)),
        color=alt.Color("New listings:Q", scale=alt.Scale(domain=[0, top], range=["#EFE7FC", "#5B2BB0"]), legend=None),
        tooltip=["Date", "New listings"]).properties(height=370, background="transparent").configure_view(stroke=None)


def short_fix(text):
    """A pill-sized version of a fix: 'Upload 5 photos instead of 1' -> 'More photos'."""
    table = {"Add at least": "Add photos", "Add photos": "Add photos", "Upload 5 photos": "More photos",
             "Upload more photos": "More photos", "Add a short video": "Add a video", "Write a fuller description": "Fuller description",
             "Give the cat a name": "Add a name", "Make the adoption free": "Lower the fee", "Vaccinate": "Vaccinate",
             "Deworm": "Deworm", "Sterilise": "Sterilise"}
    if not isinstance(text, str) or not text:
        return "Review listing"
    for start, short in table.items():
        if text.startswith(start):
            return short
    return text[:22]


def hbar(data, label, value, colors=None, suffix=""):
    """Horizontal bar chart with the value written at the end of each bar (Altair ships with Streamlit)."""
    import altair as alt
    order = list(data[label])
    color = (alt.Color(f"{label}:N", scale=alt.Scale(domain=order, range=colors), legend=None) if colors
             else alt.value(ORANGE))
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelFont="Nunito", labelFontSize=13,
                                                                     labelFontWeight=700, labelColor="#2A1410", domain=False, ticks=False)),
        x=alt.X(f"{value}:Q", title=None, axis=None))
    bars = base.mark_bar(cornerRadius=8, height=24).encode(color=color, tooltip=[label, value])
    text = base.mark_text(align="left", dx=6, color="#2A1410", font="Nunito", fontWeight=800, fontSize=13).transform_calculate(
        shown=f"datum['{value}'] + '{suffix}'").encode(text="shown:N")
    return (bars + text).properties(height=max(110, 40 * len(data)), background="transparent").configure_view(stroke=None)


# ============================================================================ Insights
FACTOR_NAMES = {
    "fully_vet_checked": "Fully vet-checked: vaccinated, dewormed and sterilised", "sterilized_label": "Sterilised",
    "age_group": "Age group", "vaccinated_label": "Vaccinated", "furlength_label": "Fur length", "dewormed_label": "Dewormed",
    "is_domestic_breed": "Domestic or mixed breed", "state": "State", "Age": "Age in months", "has_video": "Has a video",
    "maturitysize_label": "Size when grown", "color_main": "Main colour", "is_free": "Free adoption",
    "is_group_listing": "Several cats in one listing", "has_name": "Has a name", "health_label": "Health",
    "gender_label": "Gender", "Fee": "Adoption fee", "color_count": "Number of colours",
    "desc_words": "Description length in words", "PhotoAmt": "Number of photos", "Quantity": "Number of cats in the listing",
}
TESTS = {
    "Chi-square": ("Categories", "For yes/no and category factors, such as *Vaccinated* or *Age group*. "
                   "Effect size is **Cramér's V**: 0 means no link with adoption speed, 1 a perfect link."),
    "Kruskal-Wallis": ("Numbers", "For number factors, such as *Age in months* or *Number of photos*. "
                       "Effect size is **epsilon squared**: the share of the differences in adoption speed it explains."),
}
STRENGTHS = ["strong", "moderate", "small", "negligible"]


@st.cache_data
def eda_frame():
    # train + validation listings, the same rows the EDA used
    data = pd.read_csv(config.CATS_CLEAN)
    data = data[~data["PetID"].isin(config.EXCLUDED_PETS)]  # dogs listed as cats
    return data[data["split"].isin(["train", "val"])]


def stats_tests_explorer():
    path = REPORTS / "statistical_tests.csv"
    if not path.exists():
        st.caption("Run scripts/03_eda_stats.py to create the statistical tests.")
        return
    tests = pd.read_csv(path)
    st.markdown("Each factor was tested for a link with adoption speed. **Adjusted p** says whether the link could be "
                "chance: below 0.05 means it is unlikely to be, after adjusting for testing many factors at once. "
                "**Effect size** says how strong the link is: a factor can be significant but still have a tiny effect.")
    f1, f2 = st.columns([2, 1], vertical_alignment="bottom")
    strengths = f1.multiselect("Strength", STRENGTHS, default=STRENGTHS, format_func=str.capitalize, key="eda_strength")
    only_sig = f2.toggle("Only significant results", value=True, key="eda_sig")
    view = tests[tests["strength"].isin(strengths)]
    if only_sig:
        view = view[view["significant"]]
    tabs = st.tabs([f"{TESTS[t][0]}: {t}, {int((view['test'] == t).sum())} factors" for t in TESTS])
    for tab, test in zip(tabs, TESTS):
        with tab:
            st.caption(TESTS[test][1])
            part = view[view["test"] == test].sort_values("effect_size", ascending=False)
            if part.empty:
                st.markdown("No factors match these filters.")
                continue
            top = float(tests.loc[tests["test"] == test, "effect_size"].max())
            table = pd.DataFrame({
                "Factor": part["factor"].map(lambda f: FACTOR_NAMES.get(f, f)),
                "Strength": part["strength"].str.capitalize(),
                "Effect size": part["effect_size"].round(3),
                "Adjusted p": part["p_adjusted"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"),
                "Significant": part["significant"].map({True: "Yes", False: "No"}),
            })
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "Factor": st.column_config.TextColumn("Factor", width="large"),
                "Effect size": st.column_config.ProgressColumn("Effect size", min_value=0, max_value=max(top, 0.01),
                                                               format="%.3f", color="#F7731C")})


AGE_GROUP_NAMES = {"Kitten (0-3 mo)": "Kitten, 0-3 months", "Young (4-12 mo)": "Young, 4-12 months",
                   "Adult (1-6 yr)": "Adult, 1-6 years", "Senior (over 6 yr)": "Senior, over 6 years"}


def age_group_table():
    data = eda_frame()
    order = ["Kitten (0-3 mo)", "Young (4-12 mo)", "Adult (1-6 yr)", "Senior (over 6 yr)"]
    g = data.groupby("age_group")[config.TARGET]
    table = pd.DataFrame({"Listings": g.size(), "Adopted within 30 days": g.apply(lambda s: (s <= 2).mean() * 100)})
    table = table.reindex([o for o in order if o in table.index])
    table.index = table.index.map(lambda g: AGE_GROUP_NAMES.get(g, g))
    table = table.rename_axis("Age group").reset_index()
    st.caption("Share of cats adopted within a month, by age. Kittens go fastest; the share falls steadily with age.")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Adopted within 30 days": st.column_config.ProgressColumn("Adopted within 30 days", min_value=0, max_value=100,
                                                                  format="%.2f%%", color="#4E8A1E")})


def medians_table():
    data = eda_frame()
    cols = {"Age": "Age in months", "Fee": "Fee in ₱, approx.", "PhotoAmt": "Photos", "desc_words": "Description words",
            "Quantity": "Cats in listing", "color_count": "Colours"}
    table = data.groupby(config.TARGET)[list(cols)].median()
    table["Fee"] = (table["Fee"] * PHP_PER_MYR).round(-1)
    table = table.rename(columns=cols)
    table.index = [config.SPEED_LABELS.get(i, i) for i in table.index]
    st.caption("The typical listing, by median, in each adoption-speed group. The cats that waited over 100 days were "
               "noticeably older and had shorter descriptions.")
    st.dataframe(table.rename_axis("Adoption speed").reset_index(), hide_index=True, width="stretch")


EDA_CHARTS = {
    "Adoption speed distribution": "01_adoption_speed_distribution.png",
    "Adoption speed by age group": "02_speed_by_age_group.png",
    "Adoption speed by number of photos": "04_speed_by_photo_bucket.png",
    "Adoption speed by description length": "05_speed_by_desc_bucket.png",
    "Adoption speed by adoption fee": "03_speed_by_fee_label.png",
    "Adoption speed by sterilisation status": "09_speed_by_sterilized_label.png",
    "Adoption speed by vet-check status": "08_speed_by_vet_label.png",
    "Adoption speed by health condition": "07_speed_by_health_label.png",
    "Adoption speed by fur length": "11_speed_by_furlength_label.png",
    "Adoption speed by name: named vs unnamed": "06_speed_by_name_label.png",
    "Adoption speed by gender": "10_speed_by_gender_label.png",
    "Factor effect sizes": "12_factor_effect_sizes.png",
}


def section_title(icon, colour, title, sub=None):
    """A section heading with a round pastel icon, used on the Insights page."""
    st.markdown(f'<div class="sec"><span class="sec__icon sec__icon--{colour}">{icon}</span>'
                f'<div><h2 class="sec__title">{title}</h2>{f"<p class=sec__sub>{sub}</p>" if sub else ""}</div></div>',
                unsafe_allow_html=True)


def key_finding_numbers():
    """Live numbers for the Key findings cards (training and validation listings)."""
    data = eda_frame()
    target = data[config.TARGET]
    within_month = (target <= 2)
    kitten = within_month[data["age_group"] == "Kitten (0-3 mo)"].mean() * 100
    adult = within_month[data["age_group"] == "Adult (1-6 yr)"].mean() * 100
    no_photo = (target[data["PhotoAmt"] == 0] == 4).mean() * 100
    with_photo = (target[data["PhotoAmt"] > 0] == 4).mean() * 100
    # rescuer experience (the model's most important feature): first listing vs 10+ pets listed
    first = (target[data["rescuer_listings"] == 1] == 4).mean() * 100
    experienced = (target[data["rescuer_listings"] >= 10] == 4).mean() * 100
    return kitten, adult, no_photo, with_photo, first, experienced


def insights():
    page_header("What the data says")

    section_title("💡", "yellow", "Key findings", "What separates cats adopted quickly from cats that wait")
    kitten, adult, no_photo, with_photo, first, experienced = key_finding_numbers()
    c1, c2, c3, c4 = st.container(key="insight-cards").columns(4, gap="medium")
    with c1:
        card("lilac", "🐱", "Age matters most", f"{kitten:.2f}%",
             f"of kittens are adopted within a month. Only {adult:.2f}% of adult cats are.")
    with c2:
        card("orange", "📷", "Photos matter", f"{no_photo:.2f}%",
             f"of listings with no photo wait over 100 days. With a photo, only {with_photo:.2f}% do.")
    with c3:
        card("green", "🤝", "Rescuer experience", f"{first:.2f}%",
             f"of cats from first-time rescuers wait over 100 days, against {experienced:.2f}% from "
             f"rescuers with 10+ pets listed.")
    with c4:
        card("yellow", "🔍", "Small effects", "4 factors",
             "Fee, name, gender and health, each on its own, barely change how fast a cat is adopted.")

    section_title("📊", "orange", "Exploratory charts", "Pick a factor to see how adoption speed changes with it")
    available = {label: name for label, name in EDA_CHARTS.items() if (FIG / name).exists()}
    with st.container(key="box-white-eda"):
        if available:
            pick, _ = st.columns([2, 1])
            choice = pick.selectbox("Chart", list(available), key="eda_chart")
            _, mid, _ = st.columns([1, 4, 1])
            with mid:
                show_figure(available[choice])
        else:
            st.caption("Run scripts/03_eda_stats.py to create the charts.")

    section_title("🧮", "lilac", "Statistical analysis", "The tests behind the findings")
    with st.container(key="box-white-stats"):
        t1, t2, t3 = st.tabs(["Statistical tests", "Adoption by age group", "Typical listing by speed"])
        with t1:
            stats_tests_explorer()
        with t2:
            age_group_table()
        with t3:
            medians_table()

    section_title("🧠", "pink", "Model interpretability: SHAP feature importance",
                  "Which listing details the adoption model leans on most")
    with st.container(key="box-white-shap"):
        show_figures_same_size(["14_shap_long_stay.png", "15_shap_long_stay_beeswarm.png"])


# ========================================================================= Edit Listing
def go_edit(listing_id):
    """Open a saved cat on the Edit Listing page."""
    st.session_state["edit_id"] = int(listing_id)
    st.session_state.pop("edit_check", None)
    st.switch_page(PAGE_EDIT)


def edit_listing():
    models = get_models()
    choices = core.form_choices(models)
    page_header("Edit a listing",
                "Fix what NyanTag flagged, then re-check: you'll see the new risk and what could still help.")
    storage.fill_missing_details(models)
    refresh_listings(models)
    df = storage.load_listings()
    listed = df[df["status"] == "Listed"].sort_values("risk", ascending=False)
    if listed.empty:
        st.info("No listed cats to edit yet. Check a cat in the Listing Checker and press **Save to my listings**.")
        st.page_link(PAGE_CHECKER, label="Check a new cat", icon="🐱")
        return
    ids = listed["id"].astype(int).tolist()
    names = dict(zip(ids, listed["name"]))
    bands = dict(zip(ids, listed["band"]))
    risks = dict(zip(ids, listed["risk"]))
    if "id" in st.query_params:  # opened by clicking a cat row (edit?id=...)
        try:
            st.session_state["edit_id"] = int(st.query_params["id"])
        except ValueError:
            pass
        st.session_state.pop("edit_check", None)
        del st.query_params["id"]
    wanted = st.session_state.get("edit_id")
    pick = st.selectbox("Choose a cat to edit", ids, index=ids.index(wanted) if wanted in ids else 0,
                        format_func=lambda i: f"{names[i]}: {BAND_ICON[bands[i]]} {bands[i]}, {risks[i]:.2%}")
    if pick != wanted:
        st.session_state["edit_id"] = pick
        st.session_state.pop("edit_check", None)
    rec = storage.get_listing(pick)
    form0 = rec["form"]
    if not form0:
        st.warning("This cat was saved before editing was added, so its details were not kept. "
                   "Check it again in the Listing Checker and save it to be able to edit it.")
        return

    # ---- what was flagged
    c1, c2, c3 = st.container(key="edit-cards").columns(3, gap="medium")
    with c1:
        card(BAND_CARD[rec["band"]], BAND_ICON[rec["band"]], "Long-stay risk", f"{rec['risk']:.2%}",
             f"{rec['band']}: the chance this cat is still waiting after 100 days.")
    with c2:
        if rec["top_fix"]:
            card("yellow", "🛠️", "Biggest fix", short_fix(rec["top_fix"]),
                 f"Could lower the risk from {rec['risk']:.2%} to {rec['risk'] + rec['top_fix_delta']:.2%}.")
        else:
            card("yellow", "🛠️", "Biggest fix", "None", "No single simple change lowers this cat's risk much.")
    with c3:
        issues = [i for i in (json.loads(rec["photo_issues"]) if rec["photo_issues"] else []) if i != "No photos"]
        n = int(rec["n_photos"] or 0)
        card("lilac", "📷", "Photos", f"{n} photo{'' if n == 1 else 's'}",
             "No photos yet: listings without photos wait much longer." if n == 0 else
             ("Main photo problems: " + ", ".join(issues).lower() + ".") if issues else
             "No problems found in the main photo.")

    # ---- the form, filled in with the saved details
    with st.form(f"edit-{pick}"):
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.subheader("Photos")
            if rec["thumbnail"]:
                st.image(rec["thumbnail"], width=180, caption="Current main photo")
            files = st.file_uploader("Replace photos if you like. Leave empty to keep the current photos.",
                                     type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
            st.subheader("Description")
            description = st.text_area("Listing description", value=form0.get("description", ""), height=220)
        with right:
            st.subheader("About the cat")
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Name", value=form0.get("name") or rec["name"])
            years = c2.number_input("Age: years", 0, 25, int(form0["age_months"]) // 12)
            months = c3.number_input("Age: months", 0, 11, int(form0["age_months"]) % 12)
            c1, c2, c3 = st.columns(3)
            gender_names = list(GENDER)
            gender = c1.selectbox("Gender", gender_names, index=list(GENDER.values()).index(form0["gender"]))
            breeds = choices["breeds"]
            breed = c2.selectbox("Breed", breeds, index=breeds.index(form0["breed"]) if form0["breed"] in breeds else 0)
            colors = c3.multiselect("Colours, up to 3", choices["colors"], max_selections=3,
                                    default=[c for c in form0.get("colors", []) if c in choices["colors"]][:3])
            c1, c2, c3 = st.columns(3)
            fur = c1.selectbox("Fur length", list(FUR), index=list(FUR.values()).index(form0["fur_length"]))
            size = c2.selectbox("Size when grown", list(SIZE), index=list(SIZE.values()).index(form0["maturity_size"]))
            health = c3.selectbox("Health", list(HEALTH), index=list(HEALTH.values()).index(form0["health"]))
            c1, c2, c3 = st.columns(3)
            yn = list(YES_NO)
            vaccinated = c1.radio("Vaccinated", yn, index=list(YES_NO.values()).index(form0["vaccinated"]), horizontal=True)
            dewormed = c2.radio("Dewormed", yn, index=list(YES_NO.values()).index(form0["dewormed"]), horizontal=True)
            sterilized = c3.radio("Sterilised", yn, index=list(YES_NO.values()).index(form0["sterilized"]), horizontal=True)
            st.subheader("About the listing")
            c1, c2 = st.columns(2)
            quantity = c1.number_input("Cats in this listing", 1, 20, int(form0["quantity"]),
                                       help="How many cats this one post is for.")
            fee = c2.number_input("Adoption fee in ₱", 0, 45000, int(round(form0["fee"] * PHP_PER_MYR, -2)), step=100,
                                  help="Only whether the adoption is free or paid affects the risk score.")
            state = form0.get("state") or choices["states"][0]
            if models.uses_state:
                state = st.selectbox("State", choices["states"],
                                     index=choices["states"].index(state) if state in choices["states"] else 0)
            rescuer = st.number_input("Pets you've rehomed before", 1, 500, int(form0["rescuer_listings"]),
                                      help="How many pets you have put up for adoption so far, including this one.")
        submitted = st.form_submit_button("Re-check and save changes", type="primary", width="stretch")

    if submitted:
        form = {"name": name, "description": description, "breed": breed, "gender": GENDER[gender],
                "age_months": int(years * 12 + months), "colors": colors or ["Unknown"], "fur_length": FUR[fur],
                "maturity_size": SIZE[size], "health": HEALTH[health], "vaccinated": YES_NO[vaccinated],
                "dewormed": YES_NO[dewormed], "sterilized": YES_NO[sterilized], "quantity": int(quantity),
                "fee": pesos_to_ringgit(fee), "videos": int(form0.get("videos", 0)), "state": state,
                "rescuer_listings": int(rescuer)}
        with st.spinner("Re-checking..."):
            try:
                photos = [core.open_image(f) for f in (files or [])[:10]]
            except Exception:
                st.error("One of the files could not be opened as a photo. Please upload JPG or PNG images.")
                return
            probs = models.check_photos(photos) if photos else None
            listing = core.rebuild_listing(models, form, rec["features"], photos, probs)
            n_photos = len(photos) if photos else int(rec["n_photos"] or 0)
            result = core.assess(models, listing)
            _, helpful = core.what_if(models, listing, form, n_photos)
        new = storage.record_from_check(models, form, listing, photos, probs, result, helpful, name)
        keep = ["name", "age_months", "breed", "gender", "risk", "band", "top_fix", "top_fix_delta",
                "form_json", "features_json"]
        if photos:
            keep += ["n_photos", "photo_checks_passed", "photo_checks_total", "photo_issues", "thumbnail"]
        storage.update_listing(pick, {k: new[k] for k in keep})
        st.session_state["edit_check"] = {"id": f"edit-{pick}-{np.random.randint(1e9)}", "form": form, "photos": photos,
                                          "probs": probs, "listing": listing, "result": result, "helpful": helpful,
                                          "saved": True, "edited": True, "before": (rec["risk"], rec["band"]), "cat": pick}

    check = st.session_state.get("edit_check")
    if check and check.get("cat") == pick:
        before, before_band = check["before"]
        after, after_band = check["result"]["risk"], check["result"]["band"]
        change = after - before
        st.markdown(f'### Re-checked: <span class="pill" style="--pill:{BAND_COLOR[before_band]}">{BAND_ICON[before_band]} '
                    f'{before:.2%} before</span> &nbsp;to&nbsp; <span class="pill" style="--pill:{BAND_COLOR[after_band]}">'
                    f'{BAND_ICON[after_band]} {after:.2%} now</span>', unsafe_allow_html=True)
        st.caption(("Your changes lowered the risk." if change < -0.0005 else
                    "Your changes raised the risk." if change > 0.0005 else "The risk did not change.")
                   + ("" if check["photos"] else " Photos were kept as they were."))
        show_report_card(models, check)


# ======================================================================= Model Results
def photo_tag_table(models):
    """Per-tag test results of the active photo model, from the report files."""
    name = models.photo.bundle.get("name", "").replace("ConvNeXt-Tiny ", "")
    for file, column, value in (("photo_swin_results.csv", "candidate", name),
                                ("photo_boost_results.csv", "candidate", name),
                                ("photo_final_results.csv", "model", "New (8 tags)")):
        path = REPORTS / file
        if path.exists():
            df = pd.read_csv(path)
            if column in df and (df[column] == value).any():
                return df[df[column] == value]
    return None


def model_results():
    models = get_models()
    facts = core.model_facts(models)
    page_header("How well the models work")
    st.markdown("All numbers are on **test data the models never saw during training or tuning**. "
                "Every modelling choice was made on a separate validation set.")

    st.markdown("## Photo-quality model")
    st.caption(f"{no_parens(facts['photo_name'])}. Checks 8 things in each photo; trained on 9,912 labelled PetFinder photos.")
    tags = photo_tag_table(models)
    c1, c2, c3 = st.container(key="result-cards-photo").columns(3, gap="medium")
    with c1:
        card("lilac", "📸", "Macro F1", f"{facts['photo_test_f1']:.2f}" if facts["photo_test_f1"] else "-",
             "Unweighted mean F1 score across the eight photo-quality checks.")
    if tags is not None:
        with c2:
            card("orange", "🎯", "Mean AUC", f"{tags['auc'].mean():.2f}", "Mean ROC AUC across the eight checks: how well flawed photos rank above clean ones.")
        if "ap" in tags:
            with c3:
                card("yellow", "⭐", "Mean average precision", f"{tags['ap'].mean():.2f}",
                     "Mean area under the precision-recall curve; robust to rare photo issues.")
        st.write("")
        view = tags[["tag", "precision", "recall", "f1", "auc"] + (["ap"] if "ap" in tags else [])].copy()
        view["tag"] = view["tag"].map(lambda t: config.TAG_NAMES.get(t, t))
        st.dataframe(view.rename(columns={"tag": "Tag", "precision": "Precision", "recall": "Recall", "f1": "F1",
                                          "auc": "AUC", "ap": "Average precision"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="%.2f")
                                    for c in ("Precision", "Recall", "F1", "AUC", "Average precision")})

    st.markdown("## Adoption-risk model")
    name = (facts["adoption_name"] or "").replace(" (average of class probabilities)", "")
    if name.endswith(" (tuned)") and "+" in name:
        name = name[:-len(" (tuned)")] + ", all tuned, averaged"
    name = name.replace(", universal features", "")
    st.caption(f"{no_parens(name)}, using {no_parens(facts['adoption_features']).lower()}; trained on PetFinder.my cat listings.")
    c1, c2, c3, c4 = st.container(key="result-cards-adoption").columns(4, gap="medium")
    with c1:
        card("pink", "⏳", "Long-stay AUC", f"{facts['auc']:.2f}", "Probability that a cat waiting 100+ days is ranked above one adopted sooner.")
    with c2:
        card("green", "📈", "QWK", f"{facts['qwk']:.2f}", "Quadratic weighted kappa over the five speed classes, with partial credit for near misses.")
    with c3:
        card("lilac", "🎯", "Accuracy", f"{facts['accuracy']:.2%}", "Share of test cats placed in the exact speed class. Random guessing: 20%.")
    with c4:
        card("orange", "⚖️", "Macro F1", f"{facts['macro_f1']:.2f}", "Unweighted mean F1 score across the five adoption-speed classes.")
    st.write("")

    test = adoption_test_predictions()
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="box-white-bands"):
        st.markdown("### Long-stay rate by risk band")
        st.altair_chart(risk_band_chart(test), width="stretch")
    with right, st.container(key="box-white-confusion"):
        st.markdown("### Confusion matrix")
        st.altair_chart(confusion_chart(test), width="stretch")


@st.cache_resource(show_spinner=False)
def adoption_test_predictions():
    """The active adoption model's predictions on the test cats (for the two charts)."""
    from src.adoption import apply_cuts, expected_score
    models = get_models()
    bundle = models.adoption
    test = models.reference[models.reference["split"] == "test"].copy()
    if "is_dog" in bundle["numeric"]:
        test["is_dog"] = 0
    model = bundle["model"]
    score = model.score(test) if hasattr(model, "score") else expected_score(model.predict_proba(test))
    risk = models.risk(test)
    return pd.DataFrame({"actual": test[config.TARGET].to_numpy(), "predicted": apply_cuts(score, bundle["cuts"]),
                         "band": [models.band(r) for r in risk]})


def risk_band_chart(test):
    import altair as alt
    rows = []
    for b in core.BANDS:
        part = test[test["band"] == b]
        rate = float((part["actual"] == 4).mean() * 100) if len(part) else 0.0
        rows.append({"Band": b, "Label": f"{BAND_ICON[b]} {b}", "Rate": rate, "Cats": len(part),
                     "Text": f"{rate:.2f}% of {len(part)} cats"})
    data = pd.DataFrame(rows)
    overall = float((test["actual"] == 4).mean() * 100)
    order = list(data["Label"])
    base = alt.Chart(data).encode(x=alt.X("Label:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFont="Nunito",
                                  labelFontSize=13, labelFontWeight=700, labelColor="#2A1410", domain=False, ticks=False)))
    bars = base.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=70).encode(
        y=alt.Y("Rate:Q", title="Not adopted within 100 days (%)", scale=alt.Scale(domain=[0, min(100, data["Rate"].max() + 15)]),
                axis=alt.Axis(labelFont="Nunito", titleFont="Nunito", titleFontWeight=700, titleColor="#6B4A40",
                              labelColor="#6B4A40", gridColor="#F1ECE8", domain=False, ticks=False)),
        color=alt.Color("Band:N", scale=alt.Scale(domain=core.BANDS, range=[BAND_COLOR[b] for b in core.BANDS]), legend=None),
        tooltip=["Band", alt.Tooltip("Rate:Q", format=".0f", title="% waited 100+ days"), "Cats"])
    text = base.mark_text(dy=-10, font="Nunito", fontWeight=800, fontSize=13, color="#2A1410").encode(y="Rate:Q", text="Text:N")
    rule = alt.Chart(pd.DataFrame({"y": [overall], "t": [f"All test cats: {overall:.2f}%"]}))
    line = rule.mark_rule(strokeDash=[5, 4], color="#6B4A40").encode(y="y:Q")
    note = rule.mark_text(align="left", dx=4, dy=-8, x=4, font="Nunito", fontWeight=700, fontSize=12, color="#6B4A40").encode(
        y="y:Q", text="t:N")
    return (bars + text + line + note).properties(height=330, background="transparent").configure_view(stroke=None)


def confusion_chart(test):
    import altair as alt
    labels = [config.SPEED_LABELS[i] if len(config.SPEED_LABELS[i]) < 14 else "Over 100 days" for i in range(5)]
    rows = []
    for a in range(5):
        part = test[test["actual"] == a]
        for p in range(5):
            share = float((part["predicted"] == p).mean() * 100) if len(part) else 0.0
            rows.append({"Actual": labels[a], "Predicted": labels[p], "Share": share, "Text": f"{share:.2f}%"})
    data = pd.DataFrame(rows)
    axis = dict(labelFont="Nunito", labelFontSize=12, labelFontWeight=700, labelColor="#2A1410", titleFont="Nunito",
                titleFontWeight=800, titleColor="#6B4A40", domain=False, ticks=False)
    base = alt.Chart(data).encode(x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0, orient="top", labelOverlap=False,
                                                                     labelLimit=90, **{**axis, "labelFontSize": 11})),
                                  y=alt.Y("Actual:N", sort=labels, axis=alt.Axis(**axis)))
    cells = base.mark_rect(cornerRadius=6, stroke="#FFFFFF", strokeWidth=3).encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 60], range=["#FFF4EA", "#F7731C"], clamp=True), legend=None),
        tooltip=["Actual", "Predicted", alt.Tooltip("Share:Q", format=".0f", title="% of actual")])
    text = base.mark_text(font="Nunito", fontWeight=800, fontSize=13).encode(
        text="Text:N", color=alt.condition("datum.Share > 40", alt.value("#FFFFFF"), alt.value("#2A1410")))
    return (cells + text).properties(height=330, background="transparent").configure_view(stroke=None)


# ============================================================================= Sidebar
ACCOUNT_NAME, ACCOUNT_ROLE = "Precious Largo", "Cat rescuer"


def sidebar_extras():
    """The account row under the logo (replace app/static/avatar.png with a real photo to personalise it)."""
    st.sidebar.markdown(f'<div class="sb-user"><img src="app/static/avatar.png" alt="">'
                        f'<div><div class="sb-user__name">{ACCOUNT_NAME}</div><div class="sb-user__role">{ACCOUNT_ROLE}</div></div></div>',
                        unsafe_allow_html=True)


# =============================================================================== About
# Team cards: put a square photo in app/static/team/ with the file name below to replace the initials badge.
TEAM = [
    {"name": "Precious Largo", "role": "Team member", "photo": "precious.jpg", "colour": "lilac"},
    {"name": "Warren Miquiabas", "role": "Team member", "photo": "warren.jpg", "colour": "orange"},
]


def team_photo(member):
    path = STATIC / "team" / member["photo"]
    if path.exists():
        return f'<img class="tm__photo" src="app/static/team/{member["photo"]}" alt="{html.escape(member["name"])}">'
    initials = "".join(part[0] for part in member["name"].split()[:2]).upper()
    return f'<div class="tm__photo tm__photo--initials">{initials}</div>'


def about():
    facts_listings, facts_photos = "6,860", "9,912"
    st.markdown(f"""
<div class="ab-hero">
  <div class="ab-hero__text">
    <h1>About NyanTag</h1>
    <p class="lede">NyanTag helps cat rescuers write adoption listings that work. It checks the photos, estimates how
    likely a cat is to wait a long time, and shows which changes would help it find a home sooner.</p>
    <div class="ab-stats">
      <div><b>{facts_listings}</b><span>cat listings analysed</span></div>
      <div><b>{facts_photos}</b><span>labelled photos for training</span></div>
      <div><b>8</b><span>checks on every photo</span></div>
    </div>
  </div>
  <img class="ab-hero__logo" src="app/static/nyantag_about.png" alt="NyanTag logo">
</div>
<div class="ab-two">
  <div class="ab-panel ab-panel--pink"><div class="ab-panel__icon">😿</div><h3>The problem</h3>
    <p>Many shelter and rescue cats wait months for a home. Rescuers write listings without knowing which photos and
    details help, and a listing that starts badly gets little attention.</p></div>
  <div class="ab-panel ab-panel--green"><div class="ab-panel__icon">💡</div><h3>Our solution</h3>
    <p>Check every listing <b>before</b> it goes live, using what thousands of past listings reveal about which cats
    are adopted quickly and which wait, then point to the fixes that matter most.</p></div>
</div>
<h2 class="ab-h2">How it works</h2>
<div class="ab-steps">
  <div class="ab-step"><span class="ab-step__n">1</span><h4>Check the photos</h4>
    <p>Each photo is checked for 8 qualities: face and eyes visible, cat fills the frame, blur, something blocking the
    view, a person in the shot, the cat standing out, more than one animal.</p></div>
  <div class="ab-step"><span class="ab-step__n">2</span><h4>Estimate the risk</h4>
    <p>The listing gets a <b>Low, Medium or High</b> risk of the cat not being adopted within 100 days.</p></div>
  <div class="ab-step"><span class="ab-step__n">3</span><h4>Suggest fixes</h4>
    <p>Realistic changes such as more photos, a fuller description, vet care or the fee are tested on the model
    to show which lower the risk most.</p></div>
</div>
<h2 class="ab-h2">Data and method</h2>
<div class="ab-two">
  <div class="ab-src"><div class="ab-src__tag">Kaggle</div><h4>PetFinder.my Adoption Prediction</h4>
    <p>14,993 Malaysian adoption listings with how fast each pet was adopted. 6,860 cat listings used; the 8,132 dog
    listings were tested as extra training data.</p></div>
  <div class="ab-src"><div class="ab-src__tag">Kaggle</div><h4>PetFinder.my Pawpularity Contest</h4>
    <p>9,912 pet photos hand-labelled with photo-quality tags, used to train the photo checks.</p></div>
</div>
<div class="ab-chips">
  <span>ConvNeXt-Tiny</span><span>Transfer learning</span><span>Test-time augmentation</span><span>3-model ensemble</span>
  <span>LightGBM + CatBoost + logistic regression blend</span><span>Rescuer-grouped cross-validation</span><span>Ordinal cut-offs</span><span>SHAP explanations</span>
  <span>Chi-square and Kruskal-Wallis tests</span>
</div>
<div class="ab-two">
  <div class="ab-panel ab-panel--yellow"><div class="ab-panel__icon">⚠️</div><h3>Limitations</h3>
    <ul class="ab-list">
      <li><b>A risk estimate, not a promise.</b> Adoption also depends on things a listing cannot show: who sees it,
      the season, the rescuer's reach.</li>
      <li><b>Trained on Malaysian data from 2019.</b> Malaysia-only details, namely the state and the fee amount, are
      left out, and every description is read in English. Still, the model learned from how Malaysian adopters
      behaved, and the risk score has not yet been tested on listings from other countries.</li>
      <li><b>Only "free or paid" counts.</b> The fee amount is not used, because price levels differ between
      countries; the model only knows whether the adoption is free.</li>
      <li><b>Rare photo checks.</b> Focus and Blur had few examples to learn from, so they are shown as gentle
      suggestions.</li>
    </ul></div>
  <div class="ab-panel ab-panel--lilac"><div class="ab-panel__icon">🔒</div><h3>Privacy</h3>
    <ul class="ab-list">
      <li><b>Used only to check your listing.</b> Photos and details go to NyanTag only to be checked, whether you use
      it on a computer or a phone. NyanTag does not pass them to any other service.</li>
      <li><b>Nothing is kept unless you save.</b> A listing is stored only when you press <i>Save to my listings</i>.</li>
      <li><b>Your listings are yours alone.</b> On the web, each visitor gets a private copy of My Listings, starting
      from the demo cats. Nobody else can see what you save, and it is cleared after two days without use.</li>
      <li><b>Saved listings keep only the basics.</b> The cat's details, its risk result and a small thumbnail. Full
      photos are not kept.</li>
      <li><b>Your uploads don't train the model.</b> The models were trained once on a public dataset and do not learn
      from what you upload.</li>
      <li><b>Keep personal details out.</b> Leave phone numbers and home addresses out of the description; they are not
      needed for the check.</li>
    </ul></div>
</div>
<h2 class="ab-h2">Meet the team</h2>
<div class="ab-team">
{"".join(f'''<div class="tm tm--{m["colour"]}">{team_photo(m)}<div class="tm__name">{html.escape(m["name"])}</div>
<div class="tm__role">{html.escape(m["role"])}</div><img class="tm__paw" src="app/static/nyantag_icon.png" alt=""></div>''' for m in TEAM)}
</div>
""", unsafe_allow_html=True)


PAGE_CHECKER = st.Page(listing_checker, title="Listing Checker", icon=":material/fact_check:", default=True)
PAGE_LISTINGS = st.Page(my_listings, title="My Listings", icon=":material/space_dashboard:", url_path="listings")
PAGE_EDIT = st.Page(edit_listing, title="Edit Listing", icon=":material/edit:", url_path="edit")
pages = [PAGE_CHECKER, PAGE_LISTINGS, PAGE_EDIT,
         st.Page(insights, title="Insights", icon=":material/insights:", url_path="insights"),
         st.Page(model_results, title="Model Results", icon=":material/analytics:", url_path="results"),
         st.Page(about, title="About", icon=":material/info:", url_path="about")]
st.html(CSS)
st.logo(str(STATIC / "nyantag_sidebar_light.png"), icon_image=str(STATIC / "nyantag_icon.png"), size="large")
if storage.per_visitor():  # web version: who is this visitor? Kept in the address, so reloads keep it
    visitor = st.session_state.get("visitor") or st.query_params.get("v", "")
    if not storage.VISITOR_ID.fullmatch(visitor):
        visitor = uuid.uuid4().hex
    st.session_state["visitor"] = visitor
    if st.query_params.get("v") != visitor:
        st.query_params["v"] = visitor
nav = st.navigation(pages)
sidebar_extras()
nav.run()