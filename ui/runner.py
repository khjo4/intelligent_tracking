"""Start, pause, resume, and stop controls for a file or a live source."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import streamlit as st

from modules.errors import AppError
from modules.video_processor import StreamProcessor
from ui.downloads import download_file
from ui.jobs import clear_job, get_job, set_job
from ui.metrics_view import bgr_to_rgb, render_details, render_metrics

logger = logging.getLogger(__name__)


def finalize_job(job) -> dict | None:
    """Write the measured result, then release the capture."""
    result = None
    try:
        result = job.build_result()
        st.session_state.result = result
        st.session_state.result_error = None
    except Exception as exc:
        logger.exception("failed to finalize job")
        st.session_state.result_error = str(exc)
        st.error(f"تعذر حفظ النتائج النهائية: {exc}")
    finally:
        clear_job()
    return result


def _fail(job, exc: Exception) -> None:
    logger.exception("processing stopped")
    message = str(exc)
    st.session_state.result_error = message
    if getattr(job, "processed", 0) > 0:
        try:
            result = job.build_result()
            result["error"] = message
            st.session_state.result = result
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.exception("partial result failed")
        st.warning(f"توقفت المعالجة بعد حفظ ما تم قياسه. {message}")
    else:
        st.error(f"توقفت المعالجة قبل إنتاج نتائج. {message}")
    clear_job()


def isolated_settings(settings: dict) -> dict:
    """Copy the settings that must stay fixed for the life of a job."""
    return copy.deepcopy(dict(settings))


def render_monitor(job) -> None:
    """Show the latest frame and the running measurements."""
    stats = job.live_stats(include_history=False)
    total = int(stats.get("total_frames") or 0)
    if total > 0:
        st.progress(min(1.0, job.frame_idx / total), text=f"الإطار {job.frame_idx} من {total}")
    else:
        st.caption(f"إطارات تمت معالجتها: {job.processed}")
    render_metrics(stats)
    render_details(stats)
    columns = st.columns(2)
    if job.last_annotated is not None:
        columns[0].image(bgr_to_rgb(job.last_annotated), caption="الإطار المعالج", use_container_width=True)
    if job.last_mask is not None:
        columns[1].image(job.last_mask, caption="قناع المقدمة", use_container_width=True)
    elif job.last_flow is not None:
        columns[1].image(bgr_to_rgb(job.last_flow), caption="التدفق البصري", use_container_width=True)


def _is_file(value) -> Path | None:
    """Return a path only when it points at a file that is still on disk."""
    if not isinstance(value, (str, Path)) or not str(value):
        return None
    try:
        path = Path(value)
        if path.is_file():
            return path
    except OSError:
        return None
    return None


def _render_reports_button(key_prefix: str) -> None:
    """Jump to the reports page for charts, CSV, and PDF."""
    from ui.navigation import NAV_PAGES

    if not st.button(
        "عرض التقارير الكاملة",
        key=f"{key_prefix}_open_reports",
        help="الرسوم وملفات CSV وPDF",
    ):
        return
    if "reports" not in NAV_PAGES:
        st.warning("صفحة التقارير غير متاحة الآن.")
        return
    st.switch_page(NAV_PAGES["reports"])


def _render_result_media(result: dict, key_prefix: str) -> None:
    """Show the saved frame and processed video when those files still exist."""
    snapshot = _is_file(result.get("snapshot"))
    if snapshot is not None:
        st.image(str(snapshot), caption="آخر إطار محفوظ", use_container_width=True)

    output = result.get("output_video")
    video_path = _is_file(output)
    if video_path is not None:
        if video_path.suffix.lower() == ".mp4":
            st.video(str(video_path))
        download_file(
            video_path,
            "تنزيل الفيديو المعالج",
            key=f"{key_prefix}_dl_video_{video_path.stat().st_mtime_ns}",
        )
    elif isinstance(output, (str, Path)) and str(output):
        st.caption("ملف الفيديو المعالج غير موجود.")
    _render_reports_button(key_prefix)


def _render_saved_result(result: dict, key_prefix: str, *, headline: str) -> None:
    st.success(headline)
    render_metrics(result)
    _render_result_media(result, key_prefix)


def render_runner(expected_type: str, source, ready: bool, key_prefix: str) -> None:
    """Render transport controls and advance only a matching running job."""
    job = get_job()
    if job is not None and getattr(job, "source_type", None) not in {None, expected_type}:
        st.warning("توجد معالجة من مصدر آخر. أوقفها قبل تشغيل هذا المصدر.")
        if st.button("إيقاف المعالجة الأخرى", key=f"{key_prefix}_stop_other"):
            finalize_job(job)
            st.rerun()
        return

    running = job is not None and job.status == "running"
    paused = job is not None and job.status == "paused"
    c1, c2, c3, c4 = st.columns(4)
    start = c1.button("بدء", key=f"{key_prefix}_start", disabled=not ready or running or paused)
    pause = c2.button("إيقاف مؤقت", key=f"{key_prefix}_pause", disabled=not running)
    resume = c3.button("استئناف", key=f"{key_prefix}_resume", disabled=not paused)
    stop = c4.button("إيقاف", key=f"{key_prefix}_stop", disabled=job is None or job.status not in {"running", "paused"})
    if running or paused:
        st.caption("إعدادات هذه المهمة مقفلة. أي تغيير في المنزلقات يُطبَّق عند التشغيل التالي.")

    if stop and job is not None:
        finalize_job(job)
        st.success("تم إيقاف المعالجة وحفظ النتائج المتاحة")
        st.rerun()
    if pause and job is not None:
        job.pause()
        st.rerun()
    if resume and job is not None:
        job.resume()
        st.rerun()
    if start:
        try:
            processor = StreamProcessor(source, isolated_settings(st.session_state.settings), expected_type)
            set_job(processor)
        except Exception as exc:
            st.session_state.result_error = str(exc)
            if isinstance(exc, AppError):
                st.error(str(exc))
            else:
                logger.exception("failed to start")
                st.error(f"تعذر بدء المعالجة: {exc}")
        else:
            st.rerun()

    job = get_job()
    if job is None or job.source_type != expected_type:
        result = st.session_state.get("result")
        if result and result.get("source_type") == expected_type:
            _render_saved_result(result, key_prefix, headline="آخر نتيجة محفوظة في هذه الجلسة")
        return

    if job.status == "paused":
        render_monitor(job)
        st.info("متوقف مؤقتاً.")
        return

    if job.status == "running":
        chunk = max(1, int(job.settings.get("chunk_size", 3)))
        try:
            with st.spinner("جاري معالجة دفعة من الإطارات..."):
                finished = job.process_chunk(chunk)
        except Exception as exc:
            _fail(job, exc)
            return
        if get_job() is None:
            return
        render_monitor(job)
        if finished:
            result = finalize_job(job)
            st.success("اكتملت المعالجة")
            if isinstance(result, dict) and result.get("source_type") == expected_type:
                _render_result_media(result, key_prefix)
        else:
            st.rerun()
