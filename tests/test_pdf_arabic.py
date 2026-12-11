"""PDF timestamps, chart Arabic, and the direction-chart track minimum."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from config import MIN_TRACK_OBSERVATIONS
from modules.motion_analysis import MotionAnalyzer
from modules.report_generator import (
    _bar_figure,
    _font_properties,
    _line_figure,
    _pie_figure,
    _style_axis,
    chart_text,
    matplotlib_shapes_arabic,
    pdf_draw_strings,
)
from modules.text_render import arabic_font_path, shape_arabic

_BIDI_MARKS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def _visual_reading(text: str, font_path: str) -> str:
    """Right-to-left reading of the glyphs matplotlib's layout engine would draw."""
    from matplotlib import ft2font

    font = ft2font.FT2Font(font_path)
    items = list(font._layout(str(text), ft2font.LoadFlags.NO_HINTING))
    ordered = sorted(items, key=lambda item: (item.x, item.y))
    return "".join(item.char for item in ordered)[::-1]


def _render_title(text: str, prop, path) -> None:
    figure = plt.figure(figsize=(6.4, 0.7))
    figure.patch.set_facecolor("white")
    figure.text(0.5, 0.5, text, fontproperties=prop, fontsize=16, ha="center", va="center")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _pixels(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def _ink_delta(left: np.ndarray, right: np.ndarray) -> float:
    height = min(left.shape[0], right.shape[0])
    width = min(left.shape[1], right.shape[1])
    left = left[:height, :width]
    right = right[:height, :width]
    ink = (left < 240) | (right < 240)
    if not np.any(ink):
        return 0.0
    return float(np.mean(np.abs(left[ink].astype(np.int16) - right[ink].astype(np.int16))))


def test_pdf_timestamp_stays_in_clock_order_without_bidi_marks():
    drawn = pdf_draw_strings("مدة الفيديو: 00:28")
    assert "00:28" in drawn
    assert "28:00" not in "".join(drawn)
    clock = pdf_draw_strings("بداية المعالجة: 2026-01-01 13:45:02")
    assert any("13:45:02" in item for item in clock)
    assert all("02:45:13" not in item for item in clock)
    mixed = pdf_draw_strings("متوسط سرعة المعالجة مع الواجهة: 2.00 إطار/ث")
    assert "2.00" in mixed
    for item in drawn + clock + mixed:
        assert not any(mark in item for mark in _BIDI_MARKS)


def test_matplotlib_chart_text_uses_one_arabic_font():
    if _font_properties() is None:
        pytest.skip("Arabic font is not installed")
    prop = _font_properties()
    figure = _line_figure(
        [
            {"time_sec": 0, "detections": 1, "unique_cumulative": 1},
            {"time_sec": 1, "detections": 2, "unique_cumulative": 2},
        ],
        prop,
    )
    axis = figure.axes[0]
    _style_axis(axis, prop)
    family = " ".join(axis.title.get_fontproperties().get_family()).lower()
    assert any(token in family for token in ("arab", "naskh", "kufi", "tahoma", "cairo", "dejavu", "noto"))
    assert axis.xaxis.label.get_fontproperties().get_family() == axis.title.get_fontproperties().get_family()
    legend = axis.get_legend()
    assert legend.get_texts()[0].get_fontproperties().get_family() == axis.title.get_fontproperties().get_family()
    plt.close(figure)


def test_matplotlib_311_chart_arabic_is_not_reversed(tmp_path):
    """Matplotlib 3.11 shapes Arabic. Pre-shaping the title reverses it."""
    prop = _font_properties()
    font_path = arabic_font_path()
    if prop is None or not font_path:
        pytest.skip("Arabic font is not installed")
    if not matplotlib_shapes_arabic():
        pytest.skip("matplotlib is not shaping Arabic itself")

    title = "العد عبر الزمن"
    assert chart_text(title) == title
    assert chart_text(title) != shape_arabic(title)
    assert _visual_reading(title, font_path) == title
    assert _visual_reading(shape_arabic(title), font_path) != title

    figure = _line_figure(
        [
            {"time_sec": 0, "detections": 1, "unique_cumulative": 1},
            {"time_sec": 1, "detections": 3, "unique_cumulative": 2},
        ],
        prop,
    )
    axis = figure.axes[0]
    assert axis.title.get_text() == title
    assert axis.xaxis.label.get_text() == "الزمن (ثانية)"
    assert axis.yaxis.label.get_text() == "العدد"
    legend = [text.get_text() for text in axis.get_legend().get_texts()]
    assert legend == ["اكتشافات الإطار", "المسارات التراكمية"]
    assert _visual_reading(axis.title.get_text(), font_path) == title
    assert _visual_reading(axis.xaxis.label.get_text(), font_path).startswith("الزمن")
    assert _visual_reading(legend[0], font_path).startswith("اكتشافات")
    chart_path = tmp_path / "timeline.png"
    figure.savefig(chart_path, dpi=120)
    plt.close(figure)
    assert chart_path.stat().st_size > 1000

    stored = tmp_path / "stored.png"
    logical = tmp_path / "logical.png"
    shaped = tmp_path / "shaped.png"
    _render_title(axis.title.get_text(), prop, stored)
    _render_title(title, prop, logical)
    _render_title(shape_arabic(title), prop, shaped)
    stored_px = _pixels(stored)
    logical_diff = _ink_delta(stored_px, _pixels(logical))
    shaped_diff = _ink_delta(stored_px, _pixels(shaped))
    assert logical_diff < 1
    assert shaped_diff > 40

    bar_title = "الأجسام الفريدة حسب الفئة"
    bar = _bar_figure(["شخص", "سيارة"], [4, 2], bar_title, prop)
    assert bar.axes[0].title.get_text() == bar_title
    assert [tick.get_text() for tick in bar.axes[0].get_xticklabels()] == ["شخص", "سيارة"]
    assert _visual_reading(bar_title, font_path) != _visual_reading(shape_arabic(bar_title), font_path)
    plt.close(bar)
    pie_title = "توزيع الفئات الفريدة"
    pie = _pie_figure(["شخص", "سيارة"], [4, 2], pie_title, prop)
    assert pie.axes[0].title.get_text() == pie_title
    assert _visual_reading(pie_title, font_path) != _visual_reading(shape_arabic(pie_title), font_path)
    plt.close(pie)


def test_direction_counts_ignore_tracks_below_the_minimum():
    analyzer = MotionAnalyzer()
    confirmed = 45
    extra = 6
    for track in range(confirmed):
        for frame in range(MIN_TRACK_OBSERVATIONS):
            analyzer.update(track, (0.0, float(frame) * 2), frame * 0.1, frame, "person", None)
    for track in range(confirmed, confirmed + extra):
        analyzer.update(track, (0.0, 0.0), 0.0, 1, "person", None)
    assert sum(analyzer.direction_counts().values()) == confirmed
    assert len(analyzer.track_rows(0.0)) == confirmed
