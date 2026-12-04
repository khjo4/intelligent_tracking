"""Intelligent Object Detection & Tracking System entry point."""

from __future__ import annotations

import logging

import streamlit as st

from config import ensure_dirs
from modules.video_processor import enforce_storage_limits
from ui.navigation import build_pages
from ui.sidebar import render_sidebar
from ui.state import init_state
from ui.theme import inject_css, render_brand_header

logging.basicConfig(level=logging.INFO)
ensure_dirs()
enforce_storage_limits()

st.set_page_config(
    page_title="نظام ذكي لكشف وتتبع الأجسام",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_state()
inject_css()

pages = build_pages()
nav = st.navigation(pages)

with st.sidebar:
    render_sidebar()

render_brand_header()
nav.run()
