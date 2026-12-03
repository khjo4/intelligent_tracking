"""Compact session summary for the sidebar. No charts."""

from __future__ import annotations

from modules.formatting import format_count, format_fps

_BADGES = {
    "ready": "جاهز",
    "running": "جاري التحليل",
    "paused": "متوقف مؤقتاً",
    "done": "مكتمل",
    "error": "خطأ",
}


def shorten_label(text: str, limit: int = 26) -> str:
    """Collapse whitespace and truncate with an ellipsis."""
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def display_source(value: str | None, limit: int = 26) -> str | None:
    """Show a file name or stream tail instead of a long path."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "://" in text:
        label = text.split("?")[0].rstrip("/").split("/")[-1] or text
    elif "/" in text or "\\" in text:
        label = text.replace("\\", "/").rstrip("/").split("/")[-1]
    else:
        label = text
    label = shorten_label(label, limit)
    return label or None


def summarize_session(
    *,
    job_status: str | None = None,
    source_name: str | None = None,
    has_analysis: bool = False,
    result_error: str | None = None,
    unique_tracks: int | None = None,
    total_detections: int | None = None,
    fps: float | None = None,
    processed_frames: int | None = None,
) -> dict:
    """Return a badge, an optional source, and at most two metrics.

    An active job wins over a saved result. Metrics stay empty until a job
    or a completed analysis actually has numbers to show.
    """
    if job_status == "running":
        kind = "running"
    elif job_status == "paused":
        kind = "paused"
    elif result_error:
        kind = "error"
    elif has_analysis:
        kind = "done"
    else:
        kind = "ready"

    show_metrics = kind != "ready"
    metrics: list[tuple[str, str]] = []
    if show_metrics:
        count = unique_tracks if unique_tracks is not None else total_detections
        if count is not None:
            metrics.append(("عدد الكائنات", format_count(count)))
        fps_value = None
        try:
            if fps is not None:
                fps_value = float(fps)
        except (TypeError, ValueError):
            fps_value = None
        if fps_value is not None and fps_value > 0:
            metrics.append(("إطار/ث", format_fps(fps_value)))
        elif processed_frames is not None:
            metrics.append(("الإطارات", format_count(processed_frames)))
    return {
        "kind": kind,
        "badge": _BADGES[kind],
        "source": display_source(source_name),
        "metrics": tuple(metrics[:2]),
    }
