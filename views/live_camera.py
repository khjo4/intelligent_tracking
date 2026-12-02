"""Local webcam and network-camera input."""

from __future__ import annotations

import streamlit as st

from modules.errors import CameraError
from modules.video_processor import scan_webcams, test_source, validate_stream_url
from ui.metrics_view import bgr_to_rgb
from ui.runner import render_runner
from ui.session_media import render_session_bar
from ui.settings_panel import render_detection_settings, render_runtime_settings
from ui.theme import page_header


def _show_test(ok: bool, message: str, frame) -> None:
    if ok and frame is not None:
        st.success(message)
        st.image(bgr_to_rgb(frame), caption="إطار الاختبار", use_container_width=True)
    else:
        st.error(message)


def _webcam_source() -> int:
    if st.button("فحص الكاميرات"):
        with st.spinner("جاري فحص الكاميرات المتصلة..."):
            found = scan_webcams(max_index=4)
        st.session_state.webcam_indexes = found
        if found:
            st.success("الكاميرات المتاحة: " + "، ".join(str(index) for index in found))
        else:
            st.warning("لم يتم العثور على كاميرا. تأكد من توصيلها وأنها غير مستخدمة في تطبيق آخر.")
    indexes = [int(index) for index in (st.session_state.get("webcam_indexes") or [0])]
    if not indexes:
        indexes = [0]
    if st.session_state.get("webcam_index") not in indexes:
        st.session_state.webcam_index = indexes[0]
    source = int(st.selectbox("رقم الكاميرا", options=indexes, key="webcam_index"))
    if st.button("اختبار الكاميرا المحددة"):
        ok, message, frame = test_source(source, "webcam")
        _show_test(ok, message, frame)
    st.caption("على Windows تُفتح الكاميرا عبر DirectShow. الرقم المعتاد للكاميرا الافتراضية هو 0.")
    return source


def _ip_source() -> tuple[str, bool]:
    url = st.text_input(
        "عنوان البث",
        placeholder="http://192.168.1.20:8080/video",
        key="ip_camera_url",
    )
    cleaned = (url or "").strip()
    ready = False
    if cleaned:
        try:
            cleaned = validate_stream_url(cleaned)
            ready = True
        except CameraError as exc:
            st.error(str(exc))
    if st.button("اختبار اتصال البث", disabled=not ready):
        ok, message, frame = test_source(cleaned, "ip")
        _show_test(ok, message, frame)
    st.caption("العناوين المقبولة هي HTTP و HTTPS و RTSP و RTSPS. لا تُحفظ بيانات الدخول الظاهرة في العنوان مع النتائج.")
    return cleaned, ready


def render() -> None:
    page_header("الكاميرا", "كاميرا الحاسوب، أو بث HTTP/RTSP من هاتف أو كاميرا شبكية")
    render_session_bar()
    mode = st.radio(
        "مصدر الكاميرا",
        options=["webcam", "ip"],
        format_func=lambda name: "كاميرا الحاسوب" if name == "webcam" else "هاتف أو كاميرا شبكية",
        horizontal=True,
        key="camera_mode",
    )
    if mode == "ip":
        source, ready = _ip_source()
        expected = "ip"
        prefix = "ipcam"
    else:
        source = _webcam_source()
        ready = True
        expected = "webcam"
        prefix = "webcam"
    with st.expander("إعدادات الكشف", expanded=True):
        render_detection_settings()
    with st.expander("أداء البث"):
        render_runtime_settings()
    render_runner(expected, source, ready=ready, key_prefix=prefix)
