"""Analysis controls bound to one settings dictionary.

The page shows four primary controls. Everything else stays in one collapsed
expander so the same session keys and ``_sync`` path keep working.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import COCO_CLASS_NAMES, arabic_name
from modules.detector import coerce_model_path, model_choices

_FILTER_LABELS = {
    "none": "بدون",
    "gaussian": "Gaussian",
    "median": "Median",
    "bilateral": "Bilateral",
}
_MORPH_LABELS = {
    "none": "بدون",
    "erode": "تآكل",
    "dilate": "تمدد",
    "open": "فتح",
    "close": "إغلاق",
}


def _sync(settings: dict) -> None:
    """Copy widget values into the shared settings dictionary."""
    settings["model_path"] = coerce_model_path(st.session_state.set_model_path)
    settings["conf"] = float(st.session_state.set_conf)
    settings["iou"] = float(st.session_state.set_iou)
    settings["imgsz"] = int(st.session_state.set_imgsz)
    settings["classes"] = list(st.session_state.set_classes)
    settings["all_classes"] = bool(st.session_state.set_all_classes)
    settings["prefer_gpu"] = bool(st.session_state.set_prefer_gpu)
    settings["show_trajectories"] = bool(st.session_state.set_show_trajectories)
    settings["show_ids"] = bool(st.session_state.set_show_ids)
    settings["show_conf"] = bool(st.session_state.set_show_conf)
    settings["show_heatmap"] = bool(st.session_state.set_show_heatmap)
    settings["show_bg"] = bool(st.session_state.set_show_bg)
    settings["bg_method"] = st.session_state.set_bg_method
    settings["bg_history"] = int(st.session_state.set_bg_history)
    settings["bg_var_threshold"] = float(st.session_state.set_bg_var)
    settings["detect_shadows"] = bool(st.session_state.set_shadows)
    settings["show_contours"] = bool(st.session_state.set_show_contours)
    settings["min_contour_area"] = int(st.session_state.set_min_area)
    settings["morph_op"] = st.session_state.set_morph
    settings["morph_ksize"] = int(st.session_state.set_morph_k)
    settings["mask_threshold"] = int(st.session_state.set_mask_th)
    settings["filter_name"] = st.session_state.set_filter
    settings["filter_before_detect"] = bool(st.session_state.set_filter_before)
    settings["preview_filter"] = bool(st.session_state.set_preview_filter)
    settings["gaussian_ksize"] = int(st.session_state.set_gauss_k)
    settings["gaussian_sigma"] = float(st.session_state.set_gauss_s)
    settings["median_ksize"] = int(st.session_state.set_median_k)
    settings["bilateral_d"] = int(st.session_state.set_bi_d)
    settings["bilateral_sigma_color"] = float(st.session_state.set_bi_c)
    settings["bilateral_sigma_space"] = float(st.session_state.set_bi_s)
    settings["show_flow"] = bool(st.session_state.set_show_flow)
    settings["flow_method"] = st.session_state.set_flow_method
    settings["line_enabled"] = bool(st.session_state.set_line_enabled)
    settings["line_x1"] = float(st.session_state.set_line_x1)
    settings["line_y1"] = float(st.session_state.set_line_y1)
    settings["line_x2"] = float(st.session_state.set_line_x2)
    settings["line_y2"] = float(st.session_state.set_line_y2)
    settings["speed_enabled"] = bool(st.session_state.set_speed)
    settings["meters_per_pixel"] = float(st.session_state.set_mpp)
    settings["frame_stride"] = int(st.session_state.set_stride)
    settings["lost_track_buffer"] = int(st.session_state.set_lost)
    settings["chunk_size"] = int(st.session_state.set_chunk)


def _render_primary() -> None:
    """Model, confidence, classes, and the counting-line switch."""
    choices = model_choices()
    current = st.session_state.get("set_model_path")
    if current not in choices:
        st.session_state.set_model_path = coerce_model_path(current)
    st.selectbox(
        "النموذج",
        options=choices,
        format_func=lambda path: Path(path).name,
        key="set_model_path",
        help="يُقبل فقط أحد نماذج YOLO11 المعتمدة داخل مجلد models.",
    )
    st.slider("عتبة الثقة", min_value=0.05, max_value=0.95, step=0.05, key="set_conf")
    st.multiselect(
        "الفئات المطلوب كشفها",
        options=COCO_CLASS_NAMES,
        format_func=lambda name: f"{arabic_name(name)} ({name})",
        key="set_classes",
    )
    st.checkbox("كشف كل فئات COCO التي يعرفها النموذج", key="set_all_classes")
    if not st.session_state.set_all_classes and not st.session_state.set_classes:
        st.warning("اختر فئة أو فعّل كل الفئات.")
    st.checkbox("تفعيل خط العد الافتراضي", key="set_line_enabled")
    st.caption("إحداثيات الخط والسرعة وبقية الضوابط داخل الإعدادات المتقدمة.")


def _render_detection_advanced() -> None:
    left, right = st.columns(2)
    with left:
        st.slider("عتبة IoU", min_value=0.10, max_value=0.90, step=0.05, key="set_iou")
        st.selectbox("حجم دخل النموذج", options=[320, 480, 640], key="set_imgsz")
    with right:
        st.checkbox("استخدام GPU إن وُجد", key="set_prefer_gpu")
    c1, c2, c3 = st.columns(3)
    c1.checkbox("إظهار المسارات", key="set_show_trajectories")
    c2.checkbox("إظهار رقم التتبع", key="set_show_ids")
    c3.checkbox("إظهار الثقة", key="set_show_conf")


def _render_line_advanced() -> None:
    st.caption("إحداثيات الخط من 0 إلى 1.")
    a, b, c, d = st.columns(4)
    a.slider("بداية الخط X", 0.0, 1.0, step=0.01, key="set_line_x1")
    b.slider("بداية الخط Y", 0.0, 1.0, step=0.01, key="set_line_y1")
    c.slider("نهاية الخط X", 0.0, 1.0, step=0.01, key="set_line_x2")
    d.slider("نهاية الخط Y", 0.0, 1.0, step=0.01, key="set_line_y2")
    st.checkbox("إظهار الخريطة الحرارية فوق الإطار", key="set_show_heatmap")
    st.checkbox("تقدير السرعة", key="set_speed")
    st.number_input(
        "متر لكل بكسل",
        min_value=0.0,
        max_value=5.0,
        step=0.001,
        format="%.4f",
        key="set_mpp",
    )
    st.caption("كم/س تقدير. بدون قيمة المتر تبقى السرعة بالبكسل/ثانية.")


def _render_classical_advanced() -> None:
    left, right = st.columns(2)
    with left:
        st.selectbox(
            "المرشح",
            options=["none", "gaussian", "median", "bilateral"],
            key="set_filter",
            format_func=lambda name: _FILTER_LABELS[name],
        )
        st.checkbox("تطبيق المرشح قبل YOLO", key="set_filter_before")
        st.checkbox("عرض الإطار بعد المرشح", key="set_preview_filter")
        st.slider("حجم Gaussian", 1, 31, step=2, key="set_gauss_k")
        st.slider("سيجما Gaussian", 0.0, 10.0, step=0.5, key="set_gauss_s")
        st.slider("حجم Median", 3, 31, step=2, key="set_median_k")
    with right:
        st.slider("قطر Bilateral", 1, 25, step=2, key="set_bi_d")
        st.slider("Sigma Color", 10.0, 200.0, step=5.0, key="set_bi_c")
        st.slider("Sigma Space", 10.0, 200.0, step=5.0, key="set_bi_s")
        st.checkbox("إظهار قناع طرح الخلفية", key="set_show_bg")
        st.selectbox("طريقة الخلفية", options=["MOG2", "KNN"], key="set_bg_method")
        st.checkbox("إظهار مربعات الحركة من المحيطات", key="set_show_contours")
        st.slider("أقل مساحة للمحيط", 50, 5000, step=50, key="set_min_area")
    st.selectbox(
        "عملية شكلية على القناع",
        options=["none", "erode", "dilate", "open", "close"],
        format_func=lambda name: _MORPH_LABELS[name],
        key="set_morph",
    )
    e, f, g = st.columns(3)
    e.slider("حجم العنصر البنائي", 1, 21, step=2, key="set_morph_k")
    f.slider("عتبة القناع بعد الظلال", 0, 255, step=5, key="set_mask_th")
    g.slider("تاريخ نموذج الخلفية", 20, 1000, step=20, key="set_bg_history")
    st.slider("عتبة التباين في MOG2", 4.0, 80.0, step=1.0, key="set_bg_var")
    st.checkbox("تعليم الظلال في طرح الخلفية", key="set_shadows")
    st.checkbox("إظهار التدفق البصري", key="set_show_flow")
    st.radio(
        "طريقة التدفق",
        options=["farneback", "lucas_kanade"],
        horizontal=True,
        key="set_flow_method",
        format_func=lambda name: "Farneback الكثيف" if name == "farneback" else "Lucas-Kanade المتناثر",
    )


def _render_runtime_advanced() -> None:
    left, right = st.columns(2)
    left.slider("معالجة إطار واحد من كل", min_value=1, max_value=10, step=1, key="set_stride")
    right.slider("عدد الإطارات في كل دفعة", min_value=1, max_value=15, step=1, key="set_chunk")
    st.slider("ذاكرة المسارات المفقودة (إطار)", min_value=5, max_value=120, step=5, key="set_lost")


def render_settings() -> None:
    """Primary controls, then every remaining control inside one expander."""
    settings = st.session_state.settings
    _render_primary()
    with st.expander("إعدادات متقدمة", expanded=False):
        st.caption("تُنسخ هذه القيم عند بدء التحليل وتبقى ثابتة طوال المهمة.")
        detection_tab, line_tab, classical_tab, runtime_tab = st.tabs(
            ["الكشف والعرض", "الخط والسرعة", "المعالجة التقليدية", "الأداء"]
        )
        with detection_tab:
            _render_detection_advanced()
        with line_tab:
            _render_line_advanced()
        with classical_tab:
            _render_classical_advanced()
        with runtime_tab:
            _render_runtime_advanced()
    _sync(settings)
