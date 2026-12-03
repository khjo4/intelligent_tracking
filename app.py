"""Intelligent Object Detection & Tracking System entry point."""

from __future__ import annotations

import logging

import streamlit as st

from config import ensure_dirs
from modules.video_processor import enforce_storage_limits
from ui.jobs import get_job
from ui.navigation import build_pages
from ui.runner import finalize_job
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
    st.markdown("### نظام ذكي لكشف وتتبع الأجسام", text_alignment="right")
    active = get_job()
    if active is not None and active.status in {"running", "paused"}:
        st.caption(f"معالجة قائمة: {active.source_type}", text_alignment="right")
        if st.button("إيقاف", key="sidebar_stop"):
            finalize_job(active)
            st.success("تم الإيقاف")
            st.rerun()

render_brand_header()
nav.run()
