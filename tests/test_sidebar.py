"""Presets and the compact session-status summary."""

from __future__ import annotations

import pytest

from config import default_settings
from modules.detector import model_choices
from ui.presets import (
    PRESETS,
    PRESET_WIDGET_KEYS,
    apply_preset,
    matching_preset_id,
    preset_view,
    presets_locked,
    resolved_values,
    widget_updates,
    write_preset,
)
from ui.session_card import display_source, summarize_session


def test_presets_are_the_three_named_modes():
    assert [item["id"] for item in PRESETS] == ["fast", "balanced", "accurate"]
    assert [item["label"] for item in PRESETS] == ["سريع", "متوازن", "دقة عالية"]
    signatures = [tuple(sorted(resolved_values(item["id"]).items())) for item in PRESETS]
    assert len(set(signatures)) == 3


def test_preset_values_fit_the_existing_controls():
    choices = model_choices()
    for preset in PRESETS:
        values = resolved_values(preset["id"])
        assert values["model_path"] in choices
        assert values["model_path"].endswith(".pt")
        assert 0.05 <= values["conf"] <= 0.95
        assert abs(values["conf"] * 20 - round(values["conf"] * 20)) < 1e-6
        assert values["imgsz"] in {320, 480, 640}
        assert 1 <= values["frame_stride"] <= 10
        assert 1 <= values["chunk_size"] <= 15
        updates = widget_updates(preset["id"])
        assert set(updates) == set(PRESET_WIDGET_KEYS.values())


def test_apply_preset_changes_only_its_fields():
    original = default_settings()
    updated = apply_preset(original, "fast")
    assert original["conf"] == 0.35
    assert original["classes"] == updated["classes"]
    assert original["classes"] is not updated["classes"]
    assert updated["imgsz"] == 320
    assert updated["frame_stride"] == 3
    assert updated["chunk_size"] == 5
    assert updated["conf"] == pytest.approx(0.50)
    assert updated["line_enabled"] is original["line_enabled"]
    assert updated["iou"] == original["iou"]
    with pytest.raises(KeyError):
        apply_preset(original, "missing")


def test_default_settings_match_balanced_and_widgets_win():
    assert matching_preset_id(default_settings()) == "balanced"
    state = {"settings": default_settings()}
    write_preset(state, "accurate")
    assert matching_preset_id(preset_view(state)) == "accurate"
    assert state["set_model_path"].endswith("yolo11s.pt")
    assert state["set_imgsz"] == 640
    assert state["set_stride"] == 1
    assert state["settings"]["classes"] == default_settings()["classes"]
    state["set_conf"] = 0.9
    assert matching_preset_id(preset_view(state)) is None


def test_presets_lock_matches_a_running_or_paused_job():
    assert presets_locked(None) is False
    assert presets_locked(type("Job", (), {"status": "finished"})()) is False
    assert presets_locked(type("Job", (), {"status": "running"})()) is True
    assert presets_locked(type("Job", (), {"status": "paused"})()) is True


def test_session_summary_states_and_metric_cap():
    ready = summarize_session()
    assert ready["badge"] == "جاهز"
    assert ready["source"] is None
    assert ready["metrics"] == ()

    running = summarize_session(
        job_status="running",
        source_name="/videos/a-very-long-traffic-sample-name.mp4",
        has_analysis=True,
        result_error="قديم",
        unique_tracks=4,
        total_detections=20,
        fps=12.5,
        processed_frames=80,
    )
    assert running["kind"] == "running"
    assert running["badge"] == "جاري التحليل"
    assert running["source"].endswith("…")
    assert len(running["source"]) <= 26
    assert running["metrics"] == (("عدد الكائنات", "4"), ("إطار/ث", "12.50"))

    paused = summarize_session(
        job_status="paused",
        source_name="webcam:0",
        unique_tracks=1,
        processed_frames=3,
        fps=0,
    )
    assert paused["badge"] == "متوقف مؤقتاً"
    assert paused["source"] == "webcam:0"
    assert paused["metrics"] == (("عدد الكائنات", "1"), ("الإطارات", "3"))

    done = summarize_session(has_analysis=True, source_name="rtsp://10.0.0.8/live", unique_tracks=1, fps=2)
    assert done["badge"] == "مكتمل"
    assert done["source"] == "live"

    failed = summarize_session(has_analysis=True, result_error="تعذر الفتح", unique_tracks=1, fps=2)
    assert failed["badge"] == "خطأ"
    assert failed["metrics"][0] == ("عدد الكائنات", "1")


def test_display_source_uses_the_file_name():
    assert display_source(r"C:\clips\demo.mp4") == "demo.mp4"
    assert display_source("   ") is None
    assert display_source(None) is None


def _render_sidebar():
    import streamlit as st

    from ui.sidebar import render_sidebar
    from ui.state import init_state

    init_state()
    with st.sidebar:
        render_sidebar()


def test_sidebar_presets_reflect_and_apply():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_render_sidebar, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    buttons = {item.label: item for item in app.button}
    assert buttons["متوازن"].proto.type == "primary"
    assert buttons["سريع"].proto.type == "secondary"
    assert buttons["سريع"].disabled is False
    buttons["سريع"].click()
    app.run()
    assert not app.exception, app.exception
    assert app.session_state.settings["imgsz"] == 320
    assert app.session_state.settings["frame_stride"] == 3
    assert app.session_state.set_conf == pytest.approx(0.50)
    fast = next(item for item in app.button if item.label == "سريع")
    assert fast.proto.type == "primary"
    markdown = "\n".join(str(item.value) for item in app.markdown)
    assert "حالة الجلسة" in markdown
    assert "جاهز" in markdown


def test_sidebar_presets_disabled_while_paused(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    class _Paused:
        status = "paused"
        source_name = "intersection.mp4"

        def live_stats(self, include_history: bool = False) -> dict:
            _ = include_history
            return {
                "has_analysis": True,
                "source_name": "intersection.mp4",
                "unique_tracks": 2,
                "total_detections": 6,
                "avg_processing_fps": 5.0,
                "processed_frames": 9,
            }

    monkeypatch.setattr("ui.sidebar.get_job", lambda: _Paused())
    app = AppTest.from_function(_render_sidebar, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    presets = [item for item in app.button if item.label in {"سريع", "متوازن", "دقة عالية"}]
    assert len(presets) == 3
    assert all(item.disabled for item in presets)
    markdown = "\n".join(str(item.value) for item in app.markdown)
    assert "متوقف مؤقتاً" in markdown
    assert "intersection.mp4" in markdown
    assert "عدد الكائنات" in markdown
