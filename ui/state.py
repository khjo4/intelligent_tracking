"""Session-state defaults. Widget keys are created before the widgets."""

from __future__ import annotations

import streamlit as st

from config import default_settings
from ui.widget_state import reconcile_widget_state


def init_state() -> None:
    """Initialize settings, then seed widget keys from that dict on every run."""
    if "settings" not in st.session_state:
        st.session_state.settings = default_settings()
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("comparison", None)
    st.session_state.setdefault("video_path", None)
    st.session_state.setdefault("video_meta", None)
    st.session_state.setdefault("dip_video", None)
    st.session_state.setdefault("dip_meta", None)
    st.session_state.setdefault("video_label", None)
    st.session_state.setdefault("result_error", None)
    st.session_state.setdefault("last_report", None)
    reconcile_widget_state(st.session_state)
