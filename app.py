"""Intelligent Object Detection & Tracking System entry point."""

from __future__ import annotations

import logging

import streamlit as st

from config import ensure_dirs
from modules.video_processor import enforce_storage_limits
from ui.navigation import attach_home_alias, build_pages
from ui.sidebar import render_sidebar
from ui.state import init_state
from ui.theme import inject_css, render_brand_header

# منشغّل منه البرنامج بـ streamlit run app.py
logging.basicConfig(level=logging.INFO)
ensure_dirs()
enforce_storage_limits()

# إعدادات الصفحة: العنوان والأيقونة والعرض الكامل
st.set_page_config(
    page_title="نظام ذكي لكشف وتتبع الأجسام",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="auto",
)
#    ومنحمّل التصميم
init_state()
inject_css()

pages = attach_home_alias(build_pages())
current = st.navigation(pages)

with st.sidebar:
    render_sidebar(show_presets=current.url_path == "analysis")

render_brand_header()
current.run()
