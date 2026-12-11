"""PDF timestamps, chart Arabic, and the direction-chart track minimum."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from config import MIN_TRACK_OBSERVATIONS
from modules.motion_analysis import MotionAnalyzer
from modules.report_generator import _font_properties, _style_axis, prepare_mixed_line
from modules.text_render import shape_arabic


def test_pdf_timestamp_stays_in_clock_order():
    shaped = shape_arabic(prepare_mixed_line("مدة الفيديو: 00:28"))
    assert "00:28" in shaped
    assert "28:00" not in shaped
    clock = shape_arabic(prepare_mixed_line("بداية المعالجة: 2026-01-01 13:45:02"))
    assert "13:45:02" in clock
    assert "02:45:13" not in clock


def test_matplotlib_chart_text_is_shaped_with_an_arabic_font():
    if _font_properties() is None:
        pytest.skip("Arabic font is not installed")
    figure, axis = plt.subplots()
    title = "اتجاه الحركة لكل مسار"
    axis.set_title(shape_arabic(title))
    axis.set_xlabel(shape_arabic("الزمن (ثانية)"))
    axis.set_ylabel(shape_arabic("العدد"))
    axis.plot([0, 1], [1, 2], label=shape_arabic("اكتشافات الإطار"))
    axis.legend()
    prop = _font_properties()
    _style_axis(axis, prop)
    assert axis.title.get_text() == shape_arabic(title)
    font_file = str(axis.title.get_fontproperties().get_file() or "")
    assert any(token in font_file.lower() for token in ("arab", "naskh", "kufi", "tahoma", "cairo"))
    assert axis.xaxis.label.get_fontproperties().get_file() == axis.title.get_fontproperties().get_file()
    legend = axis.get_legend()
    assert legend.get_texts()[0].get_fontproperties().get_file() == axis.title.get_fontproperties().get_file()
    plt.close(figure)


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
