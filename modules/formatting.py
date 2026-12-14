"""Display helpers for durations and measured numbers."""

from __future__ import annotations

import math


def format_duration(seconds: float | None) -> str:  # تنسّق المدة بصيغة ساعة:دقيقة:ثانية
    """Format a duration as HH:MM:SS or MM:SS."""
    if seconds is None:
        return "—"
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(value) or math.isinf(value) or value < 0:
        return "—"
    total = int(round(value))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_fps(value: float | None) -> str:  # تنسّق معدل الإطارات بالثانية
    """Format a measured frame rate."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(number) or math.isinf(number) or number < 0:
        return "—"
    return f"{number:.2f}"


def format_count(value: float | int | None) -> str:  # تنسّق العدد بأرقام إنجليزية
    """Format an integer count using Western digits."""
    if value is None:
        return "0"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "0"
