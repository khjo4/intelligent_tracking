"""Metric grid and image conversion shared by several pages."""

from __future__ import annotations

import cv2
import streamlit as st

from modules.analytics import primary_metrics
from modules.formatting import format_count, format_duration, format_fps


def bgr_to_rgb(image):
    """Convert an OpenCV BGR image for Streamlit. Gray images pass through."""
    if image is None:
        return None
    if getattr(image, "ndim", 0) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render_metrics(data: dict) -> None:
    """Show the ten dashboard figures defined for the project."""
    items = primary_metrics(data)
    for start in range(0, len(items), 5):
        columns = st.columns(5)
        for column, (label, value) in zip(columns, items[start : start + 5]):
            column.metric(label, value)


def render_details(data: dict) -> None:
    """Show additional measured values that are not part of the main ten."""
    with st.expander("تفاصيل القياس"):
        st.write(
            {
                "سرعة خوارزمية الرؤية (إطار/ث)": format_fps(data.get("algorithm_fps")),
                "زمن حساب الرؤية": format_duration(data.get("compute_time_sec")),
                "مدة الفيديو": format_duration(data.get("video_duration_sec")),
                "إطارات معالجة": format_count(data.get("processed_frames")),
                "إطارات الملف": format_count(data.get("total_frames")),
                "الجهاز": data.get("device", "cpu"),
                "الدراجات الهوائية الفريدة": format_count(data.get("bicycles")),
                "الكلاب الفريدة": format_count(data.get("dogs")),
                "القطط الفريدة": format_count(data.get("cats")),
            }
        )
        st.caption("السرعتان مقيستان من زمن المعالجة الفعلي.")
