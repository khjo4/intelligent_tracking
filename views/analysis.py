"""Video-file and live-camera analysis on one page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import ALLOWED_VIDEO_EXTENSIONS, ASSETS_DIR, SAMPLE_TRAFFIC_PATH, UPLOADS_DIR, ensure_dirs
from modules.errors import AppError, CameraError, VideoOpenError
from modules.sample_media import download_traffic_sample, generate_motion_sample
from modules.video_processor import save_upload, scan_webcams, test_source, validate_stream_url
from ui.downloads import existing_file
from ui.jobs import get_job
from ui.metrics_view import bgr_to_rgb
from ui.runner import hide_source_preview, render_runner
from ui.session_media import get_shared_video, remember_video, render_session_bar
from ui.settings_panel import render_settings
from ui.theme import page_header


def list_uploaded_videos(directory: Path | None = None) -> list[Path]:
    """Return allowed videos in the uploads folder, newest first.

    ``.gitkeep`` and any other hidden name are skipped.
    """
    root = UPLOADS_DIR if directory is None else directory
    if not root.is_dir():
        return []
    found: list[Path] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    for path in entries:
        try:
            if not path.is_file() or path.name.startswith("."):
                continue
        except OSError:
            continue
        if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            continue
        found.append(path.resolve())
    found.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return found


def _use_saved_upload() -> None:
    picked = st.session_state.get("saved_upload_pick") or ""
    st.session_state.upload_pick_error = None
    if not picked:
        return
    if not Path(picked).is_file():
        st.session_state.upload_pick_error = "الملف المحدد لم يعد موجوداً."
        return
    try:
        remember_video(picked)
    except (VideoOpenError, OSError) as exc:
        st.session_state.upload_pick_error = str(exc)


def _show_metadata() -> None:
    _, meta = get_shared_video()
    if meta is None:
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("الإطارات في الثانية", f"{meta.fps:.2f}" if meta.fps else "غير معروف")
    c2.metric("المدة (ث)", f"{meta.duration_sec:.2f}" if meta.duration_sec else "غير معروف")
    c3.metric("العرض", str(meta.width))
    c4.metric("الارتفاع", str(meta.height))
    c5.metric("عدد الإطارات", str(meta.frame_count or "غير معروف"))
    st.caption(f"الترميز: {meta.fourcc} — الملف: {Path(meta.path).name}")


def _render_video_source() -> str | None:
    uploaded = st.file_uploader(
        "ملف الفيديو",
        type=["mp4", "avi", "mov"],
        key="analysis_video_upload",
    )
    if uploaded is not None:
        file_id = getattr(uploaded, "file_id", None)
        signature = ("id", file_id) if file_id else ("meta", uploaded.name, uploaded.size)
        if signature != st.session_state.get("upload_sig"):
            try:
                path = save_upload(uploaded, uploaded.name, UPLOADS_DIR)
                remember_video(path)
                st.session_state.upload_sig = signature
                st.session_state.saved_upload_pick = str(Path(path).resolve())
                st.success("تم حفظ الفيديو وأصبح متاحاً لبقية الصفحات")
            except (VideoOpenError, AppError, OSError) as exc:
                st.error(str(exc))

    uploads = list_uploaded_videos()
    if uploads:
        options = ["", *[str(path) for path in uploads]]
        if st.session_state.get("saved_upload_pick") not in options:
            st.session_state.saved_upload_pick = ""
        st.selectbox(
            "فيديو مرفوع سابقاً",
            options=options,
            format_func=lambda value: "اختر فيديو محفوظاً" if not value else Path(value).name,
            key="saved_upload_pick",
            on_change=_use_saved_upload,
        )
        if st.session_state.get("upload_pick_error"):
            st.error(str(st.session_state.upload_pick_error))

    action_a, action_b = st.columns(2)
    if action_a.button("إنشاء فيديو حركة اصطناعي", key="analysis_synthetic"):
        try:
            path = generate_motion_sample(ASSETS_DIR / "synthetic_motion.avi")
            remember_video(path, label="حركة اصطناعية")
            st.success("تم إنشاء فيديو تجريبي. الأشكال فيه ليست أجساماً يعرفها YOLO.")
        except Exception as exc:
            st.error(f"تعذر إنشاء الفيديو الاصطناعي: {exc}")
    sample_label = "استخدام العينة المرورية المحفوظة" if SAMPLE_TRAFFIC_PATH.is_file() else "تنزيل عينة مرورية للتجربة"
    if action_b.button(sample_label, key="analysis_sample"):
        try:
            path = SAMPLE_TRAFFIC_PATH if SAMPLE_TRAFFIC_PATH.is_file() else download_traffic_sample()
            remember_video(path, label="عينة مرورية")
            st.success("تم اختيار عينة المرور.")
        except (VideoOpenError, OSError, RuntimeError) as exc:
            st.error(str(exc))

    path, _meta = get_shared_video()
    if not path:
        st.info("ارفع فيديو ثم اضغط بدء. نفس الملف سيظهر في مختبر المعالجة.")
    _show_metadata()
    if not hide_source_preview(get_job()):
        with st.expander("معاينة الفيديو الأصلي", expanded=False):
            preview = existing_file(path)
            if preview is not None:
                st.video(str(preview))
            else:
                st.caption("لا يوجد فيديو للمعاينة.")
    return path


def _show_test(ok: bool, message: str, frame) -> None:
    if ok and frame is not None:
        st.success(message)
        st.image(bgr_to_rgb(frame), caption="إطار الاختبار", use_container_width=True)
    else:
        st.error(message)


def _webcam_source() -> int:
    if st.button("فحص الكاميرات", key="analysis_scan_cams"):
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
    if st.button("اختبار الكاميرا المحددة", key="analysis_test_cam"):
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
    if st.button("اختبار اتصال البث", disabled=not ready, key="analysis_test_ip"):
        ok, message, frame = test_source(cleaned, "ip")
        _show_test(ok, message, frame)
    st.caption("العناوين المقبولة هي HTTP و HTTPS و RTSP و RTSPS. لا تُحفظ بيانات الدخول الظاهرة في العنوان مع النتائج.")
    return cleaned, ready


def _render_camera_source() -> tuple[object, bool, str, str]:
    mode = st.radio(
        "مصدر الكاميرا",
        options=["webcam", "ip"],
        format_func=lambda name: "كاميرا الحاسوب" if name == "webcam" else "هاتف أو كاميرا شبكية",
        horizontal=True,
        key="camera_mode",
    )
    if mode == "ip":
        source, ready = _ip_source()
        return source, ready, "ip", "ipcam"
    return _webcam_source(), True, "webcam", "webcam"


def render() -> None:
    page_header("التحليل", "ملف فيديو أو كاميرا مباشرة")
    ensure_dirs()
    render_session_bar()
    st.caption("الإعدادات مشتركة بين التبويبين، وتُثبَّت عند الضغط على بدء.")
    render_settings()
    video_tab, camera_tab = st.tabs(["ملف فيديو", "كاميرا مباشرة"])
    with video_tab:
        path = _render_video_source()
        render_runner("file", path, ready=bool(path), key_prefix="file")
    with camera_tab:
        source, ready, expected, prefix = _render_camera_source()
        render_runner(expected, source, ready=ready, key_prefix=prefix)
