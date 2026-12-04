"""Plotly charts driven only by a measured result dictionary."""

from __future__ import annotations

import pandas as pd
import plotly.express as px

from config import arabic_name, direction_label


def _layout(figure, title: str):
    figure.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Tahoma, Arial, sans-serif", "color": "#E8EEF9"},
        margin={"l": 10, "r": 10, "t": 48, "b": 72},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.28,
            "x": 1,
            "xanchor": "right",
            "title_text": "",
        },
    )
    figure.update_xaxes(title_standoff=16)
    figure.update_layout(legend_title_text="")
    return figure


def class_bar(result: dict):
    """Bar chart of unique tracks per class."""
    counts = {arabic_name(key): int(value) for key, value in (result.get("unique_counts") or {}).items() if int(value) > 0}
    if not counts:
        return None
    frame = pd.DataFrame({"الفئة": list(counts), "العدد الفريد": list(counts.values())})
    figure = px.bar(frame, x="الفئة", y="العدد الفريد", color_discrete_sequence=["#4C8DFF"])
    return _layout(figure, "الأجسام الفريدة حسب الفئة")


def class_pie(result: dict):
    """Pie chart of the same unique-class distribution. One class is not a pie."""
    counts = {arabic_name(key): int(value) for key, value in (result.get("unique_counts") or {}).items() if int(value) > 0}
    if len(counts) < 2:
        return None
    frame = pd.DataFrame({"الفئة": list(counts), "العدد": list(counts.values())})
    figure = px.pie(frame, names="الفئة", values="العدد")
    return _layout(figure, "توزيع فئات المسارات الفريدة")


def timeline_chart(result: dict):
    """Line chart of per-frame detections and cumulative unique tracks."""
    rows = result.get("timeline") or []
    if len(rows) < 2:
        return None
    frame = pd.DataFrame(rows)
    long = frame.melt(
        id_vars=["time_sec"],
        value_vars=["detections", "unique_cumulative"],
        var_name="السلسلة",
        value_name="العدد",
    )
    names = {"detections": "اكتشافات الإطار", "unique_cumulative": "مسارات فريدة تراكمية"}
    long["السلسلة"] = long["السلسلة"].map(names)
    figure = px.line(long, x="time_sec", y="العدد", color="السلسلة")
    figure.update_layout(xaxis_title="الزمن (ثانية)", yaxis_title="العدد")
    return _layout(figure, "العد عبر زمن الفيديو")


def direction_chart(result: dict):
    """Distribution of each track's overall direction."""
    counts = {
        direction_label(key): int(value)
        for key, value in (result.get("direction_counts") or {}).items()
        if int(value) > 0
    }
    if not counts:
        return None
    frame = pd.DataFrame({"الاتجاه": list(counts), "عدد المسارات": list(counts.values())})
    figure = px.bar(frame, x="الاتجاه", y="عدد المسارات", color_discrete_sequence=["#22C55E"])
    return _layout(figure, "اتجاه الحركة لكل مسار فريد")
