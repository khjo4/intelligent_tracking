"""Analysis controls bound to one settings dictionary.

The page shows four primary controls. Everything else stays in one collapsed
expander so the same session keys and ``_sync`` path keep working.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import COCO_CLASS_NAMES, arabic_name
from modules.annotate import draw_counting_line
from modules.detector import coerce_model_path, model_choices
from modules.errors import VideoOpenError
from modules.video_processor import read_frame_at
from ui.metrics_view import bgr_to_rgb
from ui.widget_state import capture_widgets, mark_widgets_shown

_PERSIST = "session"
_FILTER_LABELS = {
    "none": "بدون",
    "gaussian": "غاوسي (Gaussian)",
    "median": "وسيط (Median)",
    "bilateral": "ثنائي الجانب (Bilateral)",
}
_BG_LABELS = {
    "MOG2": "خليط غاوسي (MOG2)",
    "KNN": "أقرب الجيران (KNN)",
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
    capture_widgets(st.session_state, settings)
    mark_widgets_shown(st.session_state)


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
        persist_state=_PERSIST,
    )
    chosen = Path(str(st.session_state.set_model_path))
    if not chosen.is_file():
        st.warning(
            f"ملف الأوزان {chosen.name} غير موجود في مجلد models. "
            "لن يُستبدل بنموذج آخر بصمت."
        )
    st.slider(
        "عتبة الثقة",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
        key="set_conf",
        persist_state=_PERSIST,
    )
    all_classes = bool(st.session_state.get("set_all_classes"))
    st.multiselect(
        "الفئات المطلوب كشفها",
        options=COCO_CLASS_NAMES,
        format_func=arabic_name,
        key="set_classes",
        placeholder="اختر الفئات",
        disabled=all_classes,
        help="الأسماء بالعربية. مثال: شخص = person، سيارة = car، حافلة = bus.",
        persist_state=_PERSIST,
    )
    st.checkbox(
        "كشف كل فئات COCO التي يعرفها النموذج",
        key="set_all_classes",
        persist_state=_PERSIST,
    )
    if not st.session_state.set_all_classes and not st.session_state.set_classes:
        st.warning("اختر فئة أو فعّل كل الفئات.")
    st.checkbox("تفعيل خط العد الافتراضي", key="set_line_enabled", persist_state=_PERSIST)
    st.caption("إحداثيات الخط والسرعة وبقية الضوابط داخل الإعدادات المتقدمة.")


def _counting_line_preview() -> None:
    """First frame of the selected video with the current line drawn on it."""
    path = st.session_state.get("video_path")
    if not path or not Path(str(path)).is_file():
        st.caption("اختر فيديو لتظهر معاينة الخط على الإطار الأول.")
        return
    try:
        frame = read_frame_at(path, 0)
    except (VideoOpenError, OSError):
        st.caption("تعذر قراءة الإطار الأول لمعاينة الخط.")
        return
    drawn = draw_counting_line(
        frame,
        float(st.session_state.set_line_x1),
        float(st.session_state.set_line_y1),
        float(st.session_state.set_line_x2),
        float(st.session_state.set_line_y2),
    )
    st.image(bgr_to_rgb(drawn), caption="معاينة خط العد على الإطار الأول", use_container_width=True)


def _render_detection_advanced() -> None:
    left, right = st.columns(2)
    with left:
        st.slider(
            "عتبة التقاطع (IoU)",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="set_iou",
            persist_state=_PERSIST,
        )
        st.selectbox(
            "حجم دخل النموذج",
            options=[320, 480, 640],
            key="set_imgsz",
            persist_state=_PERSIST,
        )
    with right:
        st.checkbox(
            "استخدام معالج الرسوميات إن وُجد (GPU)",
            key="set_prefer_gpu",
            persist_state=_PERSIST,
        )
    c1, c2, c3 = st.columns(3)
    c1.checkbox("إظهار المسارات", key="set_show_trajectories", persist_state=_PERSIST)
    c2.checkbox("إظهار رقم التتبع", key="set_show_ids", persist_state=_PERSIST)
    c3.checkbox("إظهار الثقة", key="set_show_conf", persist_state=_PERSIST)


def _render_line_advanced() -> None:
    st.caption("0 عند الحافة اليسرى أو العليا، و 1 عند الحافة المقابلة. تتحدث المعاينة مع تحريك المؤشر.")
    a, b, c, d = st.columns(4)
    a.slider(
        "بداية الخط أفقياً",
        0.0,
        1.0,
        step=0.01,
        key="set_line_x1",
        help="من الحافة اليسرى إلى الحافة اليمنى.",
        persist_state=_PERSIST,
    )
    b.slider(
        "بداية الخط رأسياً",
        0.0,
        1.0,
        step=0.01,
        key="set_line_y1",
        help="من الحافة العليا إلى الحافة السفلى.",
        persist_state=_PERSIST,
    )
    c.slider(
        "نهاية الخط أفقياً",
        0.0,
        1.0,
        step=0.01,
        key="set_line_x2",
        persist_state=_PERSIST,
    )
    d.slider(
        "نهاية الخط رأسياً",
        0.0,
        1.0,
        step=0.01,
        key="set_line_y2",
        persist_state=_PERSIST,
    )
    _counting_line_preview()
    st.checkbox("إظهار الخريطة الحرارية فوق الإطار", key="set_show_heatmap", persist_state=_PERSIST)
    st.checkbox("تقدير السرعة", key="set_speed", persist_state=_PERSIST)
    st.number_input(
        "متر لكل بكسل",
        min_value=0.0,
        max_value=5.0,
        step=0.001,
        format="%.4f",
        key="set_mpp",
        persist_state=_PERSIST,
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
            persist_state=_PERSIST,
        )
        st.checkbox("تطبيق المرشح قبل YOLO", key="set_filter_before", persist_state=_PERSIST)
        st.checkbox("عرض الإطار بعد المرشح", key="set_preview_filter", persist_state=_PERSIST)
        st.slider("حجم النواة (Gaussian)", 1, 31, step=2, key="set_gauss_k", persist_state=_PERSIST)
        st.slider("سيجما (Gaussian)", 0.0, 10.0, step=0.5, key="set_gauss_s", persist_state=_PERSIST)
        st.slider("حجم النواة (Median)", 3, 31, step=2, key="set_median_k", persist_state=_PERSIST)
    with right:
        st.slider("قطر المرشح (Bilateral)", 1, 25, step=2, key="set_bi_d", persist_state=_PERSIST)
        st.slider("سيجما اللون (Sigma Color)", 10.0, 200.0, step=5.0, key="set_bi_c", persist_state=_PERSIST)
        st.slider("سيجما المسافة (Sigma Space)", 10.0, 200.0, step=5.0, key="set_bi_s", persist_state=_PERSIST)
        st.checkbox("إظهار قناع طرح الخلفية", key="set_show_bg", persist_state=_PERSIST)
        st.selectbox(
            "طريقة طرح الخلفية",
            options=["MOG2", "KNN"],
            format_func=lambda name: _BG_LABELS[name],
            key="set_bg_method",
            persist_state=_PERSIST,
        )
        st.checkbox("إظهار مربعات الحركة من المحيطات", key="set_show_contours", persist_state=_PERSIST)
        st.slider("أقل مساحة للمحيط", 50, 5000, step=50, key="set_min_area", persist_state=_PERSIST)
    st.selectbox(
        "عملية شكلية على القناع",
        options=["none", "erode", "dilate", "open", "close"],
        format_func=lambda name: _MORPH_LABELS[name],
        key="set_morph",
        persist_state=_PERSIST,
    )
    e, f, g = st.columns(3)
    e.slider("حجم العنصر البنائي", 1, 21, step=2, key="set_morph_k", persist_state=_PERSIST)
    f.slider("عتبة القناع بعد الظلال", 0, 255, step=5, key="set_mask_th", persist_state=_PERSIST)
    g.slider("تاريخ نموذج الخلفية", 20, 1000, step=20, key="set_bg_history", persist_state=_PERSIST)
    st.slider("عتبة التباين (MOG2)", 4.0, 80.0, step=1.0, key="set_bg_var", persist_state=_PERSIST)
    st.checkbox("تعليم الظلال في طرح الخلفية", key="set_shadows", persist_state=_PERSIST)
    st.checkbox("إظهار التدفق البصري", key="set_show_flow", persist_state=_PERSIST)
    st.radio(
        "طريقة التدفق",
        options=["farneback", "lucas_kanade"],
        horizontal=True,
        key="set_flow_method",
        format_func=lambda name: "كثيف (Farneback)" if name == "farneback" else "متناثر (Lucas-Kanade)",
        persist_state=_PERSIST,
    )


def _render_runtime_advanced() -> None:
    left, right = st.columns(2)
    left.slider(
        "معالجة إطار واحد من كل",
        min_value=1,
        max_value=10,
        step=1,
        key="set_stride",
        persist_state=_PERSIST,
    )
    right.slider(
        "عدد الإطارات في كل دفعة",
        min_value=1,
        max_value=15,
        step=1,
        key="set_chunk",
        persist_state=_PERSIST,
    )
    st.slider(
        "ذاكرة المسارات المفقودة (إطار)",
        min_value=5,
        max_value=120,
        step=5,
        key="set_lost",
        persist_state=_PERSIST,
    )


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
