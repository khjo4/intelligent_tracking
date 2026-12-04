"""Start, pause, resume, and stop controls for a file or a live source."""

from __future__ import annotations

import copy
import logging
import time

import streamlit as st

from modules.errors import AppError
from modules.video_processor import StreamProcessor
from ui.downloads import download_button, existing_file
from ui.jobs import clear_job, get_job, set_job
from ui.metrics_view import bgr_to_rgb, render_details, render_metrics

logger = logging.getLogger(__name__)

SETTINGS_LOCKED_NOTE = "الإعدادات مقفلة لهذه المهمة، وتُطبَّق التغييرات على التحليل التالي فقط."


def start_disabled(*, ready: bool, running: bool, paused: bool) -> bool:
    """Keep Start off until a source is ready and no job is running or paused."""
    return (not ready) or running or paused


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


def frame_layout(has_annotated: bool, has_mask: bool, has_flow: bool) -> str:
    """``full`` for one frame, ``split`` when a mask or flow view sits beside it."""
    if not has_annotated and not has_mask and not has_flow:
        return "empty"
    if has_annotated and (has_mask or has_flow):
        return "split"
    return "full"


def job_is_active(job) -> bool:
    """True while a job is running or paused and should own the top of the page."""
    return job is not None and getattr(job, "status", None) in {"running", "paused"}


def hide_source_preview(job) -> bool:
    """Hide the raw file preview while that file is the active job."""
    return (
        job is not None
        and getattr(job, "source_type", None) == "file"
        and getattr(job, "status", None) in {"running", "paused"}
    )


def advance_live_chunk(job, steps: int, on_frame) -> bool:
    """Process one frame at a time and refresh ``on_frame`` after each step.

    Returns True when the stream has finished. Pause and Stop are read on the
    next script run, so the caller reruns after this chunk.
    """
    finished = False
    for _ in range(max(1, int(steps))):
        if getattr(job, "status", None) != "running":
            break
        finished = bool(job.process_chunk(1))
        on_frame(job)
        if finished:
            break
    return finished or getattr(job, "status", None) == "finished"


def paint_then_advance(job, steps: int, paint) -> bool:
    """Draw the frame already in memory before stepping, then advance.

    A rerun would otherwise leave the video blank until the next chunk ended.
    """
    if getattr(job, "last_annotated", None) is not None:
        paint(job)
    return advance_live_chunk(job, steps, paint)


class LiveMonitor:
    """Placeholders that stay on the page and are replaced in place."""

    def __init__(self) -> None:
        self.progress = st.empty()
        self.frames = st.empty()
        self.metrics = st.empty()
        self.details = st.empty()

    def paint(self, job, *, details: bool = True) -> None:
        started = time.perf_counter()
        try:
            stats = job.live_stats(include_history=False)
            total = int(stats.get("total_frames") or 0)
            if total > 0:
                fraction = min(1.0, float(job.frame_idx) / float(total))
                self.progress.progress(fraction, text=f"الإطار {job.frame_idx} من {total}")
            else:
                self.progress.caption(f"إطارات تمت معالجتها: {job.processed}")
            self._paint_frames(job)
            with self.metrics.container():
                render_metrics(stats)
            if details:
                with self.details.container():
                    render_details(stats)
        finally:
            elapsed = time.perf_counter() - started
            active = getattr(job, "active_time", None)
            if isinstance(active, (int, float)):
                job.active_time = float(active) + elapsed

    def _paint_frames(self, job) -> None:
        annotated = job.last_annotated
        mask = job.last_mask
        flow = job.last_flow
        layout = frame_layout(annotated is not None, mask is not None, flow is not None)
        if layout == "empty":
            self.frames.empty()
            return
        with self.frames.container():
            if layout == "full":
                _show_single_frame(annotated, mask, flow)
                return
            left, right = st.columns(2)
            left.image(bgr_to_rgb(annotated), caption="الإطار المعالج", use_container_width=True)
            if mask is not None:
                right.image(mask, caption="قناع المقدمة", use_container_width=True)
            else:
                right.image(bgr_to_rgb(flow), caption="التدفق البصري", use_container_width=True)


def _show_single_frame(annotated, mask, flow) -> None:
    if annotated is not None:
        st.image(bgr_to_rgb(annotated), caption="الإطار المعالج", use_container_width=True)
    elif mask is not None:
        st.image(mask, caption="قناع المقدمة", use_container_width=True)
    elif flow is not None:
        st.image(bgr_to_rgb(flow), caption="التدفق البصري", use_container_width=True)


def render_monitor(job) -> None:
    """Show the live frame above the measurements."""
    LiveMonitor().paint(job)


@st.fragment(run_every=0.2)
def _live_camera_fragment(key_prefix: str) -> None:
    """Advance a live camera without rerunning the rest of the page.

    A full ``st.rerun`` on every frame is what fades the whole interface in
    and out. This fragment replaces only its own frame and metrics.
    """
    _ = key_prefix
    job = get_job()
    if job is None or getattr(job, "status", None) != "running":
        return
    if getattr(job, "source_type", None) == "file":
        return
    monitor = LiveMonitor()
    try:
        if getattr(job, "last_annotated", None) is not None:
            monitor.paint(job, details=False)
        finished = advance_live_chunk(job, 1, lambda current: monitor.paint(current, details=False))
        monitor.paint(job, details=True)
    except Exception as exc:
        _fail(job, exc)
        st.rerun()
        return
    if finished or get_job() is None:
        if get_job() is not None:
            finalize_job(job)
        st.rerun()


def _open_report_button(key_prefix: str) -> None:
    from ui.session_media import page_ref

    if st.button("عرض التقرير الكامل", key=f"{key_prefix}_open_report"):
        page = page_ref("reports")
        if page is not None:
            st.switch_page(page)


def render_saved_output(result: dict, *, key_prefix: str) -> None:
    """Play and download a finished video, and link to the full report."""
    video = existing_file(result.get("output_video"))
    if video is not None and video.suffix.lower() == ".mp4":
        st.video(str(video))
    if result.get("output_video"):
        download_button(result["output_video"], "تنزيل الفيديو المعالج", key_prefix=key_prefix)
    snapshot = existing_file(result.get("snapshot"))
    if snapshot is not None:
        st.image(str(snapshot), caption="آخر إطار محفوظ", use_container_width=True)
    _open_report_button(key_prefix)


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
    if running or paused:
        st.caption(SETTINGS_LOCKED_NOTE)
    c1, c2, c3, c4 = st.columns(4)
    start = c1.button(
        "بدء",
        key=f"{key_prefix}_start",
        type="primary",
        disabled=start_disabled(ready=ready, running=running, paused=paused),
    )
    pause = c2.button("إيقاف مؤقت", key=f"{key_prefix}_pause", disabled=not running)
    resume = c3.button("استئناف", key=f"{key_prefix}_resume", disabled=not paused)
    stop = c4.button("إيقاف", key=f"{key_prefix}_stop", disabled=job is None or job.status not in {"running", "paused"})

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
        if result and result.get("source_type") == expected_type and result.get("has_analysis"):
            st.success("آخر نتيجة محفوظة في هذه الجلسة")
            render_metrics(result)
            render_saved_output(result, key_prefix=key_prefix)
        return

    if job.status == "paused":
        render_monitor(job)
        st.info("متوقف مؤقتاً.")
        return

    if job.status == "running" and getattr(job, "source_type", None) != "file":
        _live_camera_fragment(key_prefix)
        return

    if job.status == "running":
        monitor = LiveMonitor()
        chunk = max(1, int(job.settings.get("chunk_size", 3)))
        try:
            if job.last_annotated is not None:
                monitor.paint(job, details=True)
            finished = advance_live_chunk(job, chunk, lambda current: monitor.paint(current, details=False))
            monitor.paint(job, details=True)
        except Exception as exc:
            _fail(job, exc)
            return
        if get_job() is None:
            return
        if finished:
            result = finalize_job(job)
            st.success("اكتملت المعالجة")
            if result and result.get("has_analysis"):
                render_saved_output(result, key_prefix=key_prefix)
        else:
            st.rerun()
