"""Upload a video file and process it independently of any camera."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    ASSETS_DIR,
    SAMPLE_TRAFFIC_PATH,
    UPLOADS_DIR,
    ensure_dirs,
)
from modules.errors import AppError, VideoOpenError
from modules.sample_media import download_traffic_sample, generate_motion_sample
from modules.video_processor import save_upload
from ui.runner import render_runner
from ui.session_media import get_shared_video, remember_video, render_session_bar
from ui.settings_panel import (
    render_detection_settings,
    render_motion_settings,
    render_runtime_settings,
    render_traditional_settings,
)
from ui.theme import page_header


def list_uploaded_videos(directory: Path | None = None) -> list[Path]:
    """Return saved uploads, newest first, skipping placeholders and other files."""
    root = UPLOADS_DIR if directory is None else Path(directory)
    if not root.is_dir():
        return []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    found: list[Path] = []
    for path in entries:
        if path.name == ".gitkeep" or not path.is_file():
            continue
        if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            continue
        try:
            found.append(path.resolve())
        except OSError:
            continue

    def _by_newest(item: Path) -> tuple[float, str]:
        try:
            # Negative mtime sorts the newest file first.
            stamp = -item.stat().st_mtime
        except OSError:
            stamp = 0.0
        return (stamp, item.name.casefold())

    found.sort(key=_by_newest)
    return found


def _upload_label(value: str) -> str:
    if not value:
        return "اختر فيديو مرفوعاً سابقاً"
    return Path(value).name


def _active_upload_choice(options: list[str]) -> str:
    current = st.session_state.get("video_path")
    if not current:
        return ""
    try:
        resolved = str(Path(current).resolve())
    except OSError:
        resolved = str(current)
    if resolved in options:
        return resolved
    if str(current) in options:
        return str(current)
    return ""


def _apply_previous_upload() -> None:
    selected = st.session_state.get("previous_upload_choice")
    if not selected:
        return
    try:
        remember_video(selected)
    except (VideoOpenError, AppError, OSError) as exc:
        st.session_state.previous_upload_error = str(exc)
    else:
        st.session_state.previous_upload_notice = "تم اختيار الفيديو المحفوظ"


def _render_previous_uploads() -> None:
    files = list_uploaded_videos()
    if not files:
        return
    options = [str(path) for path in files]
    active = _active_upload_choice(options)
    if st.session_state.get("previous_upload_choice") != active:
        st.session_state.previous_upload_choice = active
    st.selectbox(
        "فيديوهات مرفوعة سابقاً",
        options=["", *options],
        format_func=_upload_label,
        key="previous_upload_choice",
        on_change=_apply_previous_upload,
        help="بعد تحديث الصفحة يمكن اختيار فيديو رُفع سابقاً من دون رفعه مرة أخرى.",
    )
    notice = st.session_state.pop("previous_upload_notice", None)
    if notice:
        st.success(notice)
    error = st.session_state.pop("previous_upload_error", None)
    if error:
        st.error(error)


def _render_source_preview(path: str | None) -> None:
    if not path:
        return
    file_path = Path(path)
    if not file_path.is_file():
        return
    with st.expander("معاينة الفيديو الأصلي"):
        st.video(str(file_path))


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


def render() -> None:
    page_header("تحليل الفيديو", "ملف mp4 أو avi أو mov")
    ensure_dirs()
    render_session_bar()

    uploaded = st.file_uploader("ملف الفيديو", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        file_id = getattr(uploaded, "file_id", None)
        signature = ("id", file_id) if file_id else ("meta", uploaded.name, uploaded.size)
        if signature != st.session_state.get("upload_sig"):
            try:
                path = save_upload(uploaded, uploaded.name, UPLOADS_DIR)
                remember_video(path)
                st.session_state.upload_sig = signature
                st.success("تم حفظ الفيديو وأصبح متاحاً لبقية الصفحات")
            except (VideoOpenError, AppError, OSError) as exc:
                st.error(str(exc))

    _render_previous_uploads()

    action_a, action_b = st.columns(2)
    if action_a.button("إنشاء فيديو حركة اصطناعي"):
        try:
            path = generate_motion_sample(ASSETS_DIR / "synthetic_motion.avi")
            remember_video(path, label="حركة اصطناعية")
            st.success("تم إنشاء فيديو تجريبي. الأشكال فيه ليست أجساماً يعرفها YOLO.")
        except Exception as exc:
            st.error(f"تعذر إنشاء الفيديو الاصطناعي: {exc}")
    sample_label = "استخدام العينة المرورية المحفوظة" if SAMPLE_TRAFFIC_PATH.is_file() else "تنزيل عينة مرورية للتجربة"
    if action_b.button(sample_label):
        try:
            path = SAMPLE_TRAFFIC_PATH if SAMPLE_TRAFFIC_PATH.is_file() else download_traffic_sample()
            remember_video(path, label="عينة مرورية")
            st.success("تم اختيار عينة المرور.")
        except (VideoOpenError, OSError, RuntimeError) as exc:
            st.error(str(exc))

    path, _meta = get_shared_video()
    if not path:
        st.info("ارفع فيديو ثم اضغط بدء. نفس الملف سيظهر تلقائياً في المعالجة والمقارنة.")
    _show_metadata()
    _render_source_preview(path)

    with st.expander("إعدادات الكشف والتتبع", expanded=True):
        render_detection_settings()
    with st.expander("إعدادات خط العد والخريطة الحرارية والسرعة"):
        render_motion_settings()
    with st.expander("المعالجة التقليدية أثناء الفيديو"):
        render_traditional_settings()
    with st.expander("أداء المعالجة"):
        render_runtime_settings()

    render_runner("file", path, ready=bool(path), key_prefix="file")
