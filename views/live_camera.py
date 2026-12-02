"""Local laptop webcam input."""

from __future__ import annotations

import streamlit as st

from modules.video_processor import test_source
from ui.metrics_view import bgr_to_rgb
from ui.runner import render_runner
from ui.session_media import render_session_bar
from ui.settings_panel import render_detection_settings, render_runtime_settings
from ui.theme import page_header


def render() -> None:
    page_header("الكاميرا", "استخدم الكاميرا الافتراضية المتصلة بهذا الجهاز")
    render_session_bar()
    source = 0
    if st.button("اختبار الكاميرا"):
        ok, message, frame = test_source(source, "webcam")
        if ok and frame is not None:
            st.success(message)
            st.image(bgr_to_rgb(frame), caption="إطار الاختبار", use_container_width=True)
        else:
            st.error(message)

    with st.expander("إعدادات الكشف", expanded=True):
        render_detection_settings()
    with st.expander("أداء البث"):
        render_runtime_settings()
    render_runner("webcam", source, ready=True, key_prefix="webcam")
