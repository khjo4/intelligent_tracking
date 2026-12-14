"""Video-file and live-camera analysis on one page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import ALLOWED_VIDEO_EXTENSIONS, ASSETS_DIR, SAMPLE_TRAFFIC_PATH, UPLOADS_DIR, ensure_dirs
from modules.errors import AppError, VideoOpenError
from modules.sample_media import ensure_traffic_sample, generate_motion_sample
from modules.video_processor import display_video_name, save_upload
from ui.downloads import existing_file
from ui.jobs import get_job
from ui.runner import hide_source_preview, job_is_active, render_runner
from ui.session_media import get_shared_video, remember_video, render_session_bar
from ui.settings_panel import render_settings
from ui.theme import page_header


def list_uploaded_videos(directory: Path | None = None) -> list[Path]: #بتجيب الفيديوهات المرفوعة الأحدث أولاً
    """Return allowed videos in the uploads folder, newest first.

    ``.gitkeep`` and any other hidden name are skipped.
    """
    # إذا ما انبعت مجلد، منستخدم مجلد الرفع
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
            # منتجاهل الملفات المخفية
            if not path.is_file() or path.name.startswith("."):
                continue
        except OSError:
            continue
        # منقبل بس صيغ الفيديو المسموحة
        if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            continue
        found.append(path.resolve())
    # منرتّب الفيديوهات من الأحدث للأقدم
    found.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return found


def _use_saved_upload() -> None: #بتستخدم الفيديو المرفوع سابقاً
    picked = st.session_state.get("saved_upload_pick") or ""
    st.session_state.upload_pick_error = None
    if not picked:
        return
    # إذا الملف انحذف منطلّع رسالة خطأ
    if not Path(picked).is_file():
        st.session_state.upload_pick_error = "الملف المحدد لم يعد موجوداً."
        return
    try:
        # منعتمد الفيديو المختار كفيديو حالي لكل الصفحات
        remember_video(picked)
    except (VideoOpenError, OSError) as exc:
        st.session_state.upload_pick_error = str(exc)


def _show_metadata() -> None: #بتعرض المعلومات المتعلقة بالفيديو
    _, meta = get_shared_video()
    if meta is None:
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("الإطارات في الثانية", f"{meta.fps:.2f}" if meta.fps else "غير معروف")
    c2.metric("المدة (ث)", f"{meta.duration_sec:.2f}" if meta.duration_sec else "غير معروف")
    c3.metric("العرض", str(meta.width))
    c4.metric("الارتفاع", str(meta.height))
    c5.metric("عدد الإطارات", str(meta.frame_count or "غير معروف"))
    st.caption(f"الترميز: {meta.fourcc} — الملف: {display_video_name(meta.path)}")


def _render_video_source() -> str | None: #بتعرض الفيديو المرفوع
    # مربع رفع الفيديو (mp4 وavi وmov)
    uploaded = st.file_uploader(
        "ملف الفيديو",
        type=["mp4", "avi", "mov"],
        key="analysis_video_upload",
    )
    if uploaded is not None:
        file_id = getattr(uploaded, "file_id", None)
        # توقيع للملف مشان ما ينحفظ نفس الفيديو مرتين
        signature = ("id", file_id) if file_id else ("meta", uploaded.name, uploaded.size)
        if signature != st.session_state.get("upload_sig"):
            try:
                # منحفظ الفيديو بمجلد الرفع ومنعتمده
                path = save_upload(uploaded, uploaded.name, UPLOADS_DIR)
                remember_video(path)
                st.session_state.upload_sig = signature
                st.session_state.saved_upload_pick = str(Path(path).resolve())
                st.success("تم حفظ الفيديو وأصبح متاحاً لبقية الصفحات")
            except (VideoOpenError, AppError, OSError) as exc:
                st.error(str(exc))

    # قائمة الفيديوهات المرفوعة سابقاً
    uploads = list_uploaded_videos()
    if uploads:
        options = ["", *[str(path) for path in uploads]]
        if st.session_state.get("saved_upload_pick") not in options:
            st.session_state.saved_upload_pick = ""
        st.selectbox(
            "فيديو مرفوع سابقاً",
            options=options,
            format_func=lambda value: "اختر فيديو محفوظاً" if not value else display_video_name(value),
            key="saved_upload_pick",
            on_change=_use_saved_upload,
        )
        if st.session_state.get("upload_pick_error"):
            st.error(str(st.session_state.upload_pick_error))

    st.caption(
        "عينة الشارع بمستوى النظر وفيها مشاة ومركبات، وهي المناسبة لكشف YOLO. "
        "فيديو الحركة الاصطناعي مربع ودائرة فقط، لطرح الخلفية والتدفق، وليس لكشف YOLO."
    )
    action_a, action_b = st.columns(2)
    # زر الفيديو الاصطناعي: لطرح الخلفية بس، مش لـ YOLO
    if action_a.button(
        "فيديو حركة اصطناعي (طرح الخلفية فقط)",
        key="analysis_synthetic",
        help="ليس لفئات YOLO. المربع والدائرة لتجربة الحركة وطرح الخلفية.",
    ):
        try:
            path = generate_motion_sample(ASSETS_DIR / "synthetic_motion.avi")
            remember_video(path, label="حركة اصطناعية — طرح الخلفية فقط")
            st.success("تم إنشاء فيديو الحركة. هو لطرح الخلفية والتدفق فقط، وYOLO لا يتعرّف على أشكاله.")
        except (OSError, RuntimeError) as exc:
            st.error(f"تعذر إنشاء الفيديو الاصطناعي: {exc}")
    sample_ready = SAMPLE_TRAFFIC_PATH.is_file() and SAMPLE_TRAFFIC_PATH.stat().st_size > 100_000
    sample_label = "استخدام عينة الشارع المحفوظة" if sample_ready else "تنزيل عينة شارع (مشاة ومركبات)"
    # زر عينة الشارع: فيها مشاة ومركبات، ومناسبة لـ YOLO
    if action_b.button(sample_label, key="analysis_sample", help="مقطع بمستوى النظر لشارع فيه مشاة ومركبات."):
        try:
            path = ensure_traffic_sample()
            remember_video(path, label="عينة شارع")
            st.success("تم اختيار عينة الشارع. الملف يُعاد استخدامه ولا يُنسخ إلى مجلد الرفع.")
        except (VideoOpenError, OSError, RuntimeError) as exc:
            st.error(str(exc))

    path, _meta = get_shared_video()
    if not path:
        st.info("ارفع فيديو ثم اضغط بدء. نفس الملف سيظهر في مختبر المعالجة.")
    # منعرض معلومات الفيديو
    _show_metadata()
    if not hide_source_preview(get_job()):
        with st.expander("معاينة الفيديو الأصلي", expanded=False):
            preview = existing_file(path)
            if preview is not None:
                st.video(str(preview))
            else:
                st.caption("لا يوجد فيديو للمعاينة.")
    return path


def _render_active_runner(job) -> None: #بتعرض التقدّم والإطار المباشر، يا للكاميرا يا للملف
    """Transport, progress, and the live frame for the job that is already open."""
    # إذا المصدر كاميرا منشغّل الكاميرا، وإلا منشغّل ملف الفيديو
    if getattr(job, "source_type", None) == "webcam":
        render_runner("webcam", 0, ready=True, key_prefix="webcam")
        return
    path, _meta = get_shared_video()
    render_runner("file", path or getattr(job, "source", None), ready=bool(path or getattr(job, "source", None)), key_prefix="file")


def render() -> None: #بتعرض التحليل
    ensure_dirs()
    job = get_job()
    # إذا في تحليل شغّال، منعرض المعالجة الجارية والإعدادات مخبّاية
    if job_is_active(job):
        page_header("التحليل", "المعالجة الجارية")
        _render_active_runner(job)
        with st.expander("الإعدادات ومعلومات المصدر", expanded=False):
            render_session_bar()
            st.caption("الإعدادات مقفلة لهذه المهمة. غيّرها هنا لتُطبَّق على التحليل التالي.")
            render_settings()
            if getattr(job, "source_type", None) == "webcam":
                st.caption("المصدر الحالي: كاميرا اللابتوب.")
            else:
                _render_video_source()
        return

    # إذا ما في تحليل شغّال، منعرض الصفحة العادية
    page_header("التحليل", "ملف فيديو أو كاميرا مباشرة")
    render_session_bar()
    st.caption("الإعدادات مشتركة بين التبويبين، وتُثبَّت عند الضغط على بدء.")
    # لوحة الإعدادات المشتركة
    render_settings()
    # التبويبين: ملف فيديو وكاميرا مباشرة
    video_tab, camera_tab = st.tabs(["ملف فيديو", "كاميرا مباشرة"])
    with video_tab:
        path = _render_video_source()
        render_runner("file", path, ready=bool(path), key_prefix="file")
    with camera_tab:
        st.caption("تستخدم كاميرا اللابتوب مباشرة.")
        render_runner("webcam", 0, ready=True, key_prefix="webcam")
