"""Session-state defaults. Widget keys are created before the widgets."""

from __future__ import annotations

import streamlit as st

from config import default_settings
from modules.detector import coerce_model_path, model_choices


def init_state() -> None:
    """Initialize settings and widget values without overwriting user choices."""
    if "settings" not in st.session_state:
        st.session_state.settings = default_settings()
    st.session_state.settings["model_path"] = coerce_model_path(st.session_state.settings.get("model_path"))
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("comparison", None)
    st.session_state.setdefault("video_path", None)
    st.session_state.setdefault("video_meta", None)
    st.session_state.setdefault("dip_video", None)
    st.session_state.setdefault("dip_meta", None)
    st.session_state.setdefault("video_label", None)
    st.session_state.setdefault("result_error", None)
    st.session_state.setdefault("last_report", None)
    settings = st.session_state.settings
    defaults = {
        "set_model_path": settings["model_path"],
        "set_conf": float(settings["conf"]),
        "set_iou": float(settings["iou"]),
        "set_imgsz": int(settings["imgsz"]),
        "set_classes": list(settings["classes"]),
        "set_all_classes": bool(settings["all_classes"]),
        "set_prefer_gpu": bool(settings["prefer_gpu"]),
        "set_show_trajectories": bool(settings["show_trajectories"]),
        "set_show_ids": bool(settings["show_ids"]),
        "set_show_conf": bool(settings["show_conf"]),
        "set_show_heatmap": bool(settings["show_heatmap"]),
        "set_show_bg": bool(settings["show_bg"]),
        "set_bg_method": settings["bg_method"],
        "set_bg_history": int(settings["bg_history"]),
        "set_bg_var": float(settings["bg_var_threshold"]),
        "set_shadows": bool(settings["detect_shadows"]),
        "set_show_contours": bool(settings["show_contours"]),
        "set_min_area": int(settings["min_contour_area"]),
        "set_morph": settings["morph_op"],
        "set_morph_k": int(settings["morph_ksize"]),
        "set_mask_th": int(settings["mask_threshold"]),
        "set_filter": settings["filter_name"],
        "set_filter_before": bool(settings["filter_before_detect"]),
        "set_preview_filter": bool(settings["preview_filter"]),
        "set_gauss_k": int(settings["gaussian_ksize"]),
        "set_gauss_s": float(settings["gaussian_sigma"]),
        "set_median_k": int(settings["median_ksize"]),
        "set_bi_d": int(settings["bilateral_d"]),
        "set_bi_c": float(settings["bilateral_sigma_color"]),
        "set_bi_s": float(settings["bilateral_sigma_space"]),
        "set_show_flow": bool(settings["show_flow"]),
        "set_flow_method": settings["flow_method"],
        "set_line_enabled": bool(settings["line_enabled"]),
        "set_line_x1": float(settings["line_x1"]),
        "set_line_y1": float(settings["line_y1"]),
        "set_line_x2": float(settings["line_x2"]),
        "set_line_y2": float(settings["line_y2"]),
        "set_speed": bool(settings["speed_enabled"]),
        "set_mpp": float(settings["meters_per_pixel"]),
        "set_stride": int(settings["frame_stride"]),
        "set_lost": int(settings["lost_track_buffer"]),
        "set_chunk": int(settings["chunk_size"]),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    choices = model_choices()
    if st.session_state.get("set_model_path") not in choices:
        st.session_state.set_model_path = coerce_model_path(settings.get("model_path"))
        settings["model_path"] = st.session_state.set_model_path
