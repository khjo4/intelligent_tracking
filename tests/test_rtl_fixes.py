"""Regression tests for the Arabic UI fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import default_settings
from modules.annotate import draw_counting_line
from modules.filenames import display_filename
from modules.report_generator import report_paragraphs, report_source_label, wrap_logical_line
from modules.sample_media import ensure_traffic_sample
from ui.charts import class_pie
from ui.presets import unavailable_preset_message, write_preset
from ui.runner import job_is_active
from ui.widget_state import WIDGETS_SHOWN, reconcile_widget_state
from views.reports import format_detections_preview, list_saved_media


def test_preset_then_page_reset_keeps_classes_and_checks():
    """Streamlit remounts unrendered widgets at their element defaults.

    A preset used to refresh only its own keys, so coming back to analysis
    cleared the class list and turned the counting line, ids, and trails off.
    """
    state = {"settings": default_settings()}
    reconcile_widget_state(state)
    state["set_classes"] = ["person", "car"]
    state["set_line_enabled"] = True
    state["set_show_ids"] = True
    state["set_show_trajectories"] = True
    state[WIDGETS_SHOWN] = True
    reconcile_widget_state(state)
    write_preset(state, "fast")
    assert state["settings"]["classes"] == ["person", "car"]
    assert state["settings"]["line_enabled"] is True
    assert state["settings"]["conf"] == pytest.approx(0.40)

    # Leave the page: Streamlit puts the element defaults back in the keys.
    state["set_classes"] = []
    state["set_line_enabled"] = False
    state["set_show_ids"] = False
    state["set_show_trajectories"] = False
    state[WIDGETS_SHOWN] = False
    reconcile_widget_state(state)

    assert state["set_classes"] == ["person", "car"]
    assert state["set_line_enabled"] is True
    assert state["set_show_ids"] is True
    assert state["set_show_trajectories"] is True
    assert state["set_conf"] == pytest.approx(0.40)
    assert state["settings"]["classes"] == ["person", "car"]


def test_display_filename_strips_the_storage_prefix():
    internal = "/data/uploads/20261204_133830_421601_4c50efdd_store15.mp4"
    assert display_filename(internal) == "store15.mp4"
    assert display_filename(r"C:\clips\demo.mp4") == "demo.mp4"
    assert display_filename("webcam:0") == "webcam:0"


def test_detection_preview_uses_arabic_headers_and_dashes():
    frame = pd.DataFrame(
        [
            {
                "frame": 3,
                "time_sec": 0.2,
                "track_id": None,
                "class_name": "person",
                "class_name_ar": "شخص",
                "confidence": 0.9,
                "x1": 1,
                "y1": 2,
                "x2": 3,
                "y2": 4,
                "direction": "left",
                "direction_ar": None,
                "speed_px_s": "None",
                "speed_kmh_est": None,
            }
        ]
    )
    view = format_detections_preview(frame)
    assert list(view.columns)[0] == "الفئة"
    assert list(view.columns)[1] == "الاتجاه"
    assert "person" not in view.columns
    assert view.iloc[0]["الفئة"] == "شخص"
    assert view.iloc[0]["المسار"] == "—"
    assert view.iloc[0]["الاتجاه"] == "—"
    assert view.iloc[0]["بكسل/ث"] == "—"
    assert view.iloc[0]["كم/س"] == "—"


def test_report_source_is_the_filename_and_settings_are_separate_lines():
    source = "/tmp/secret-uploads/20261204_133830_421601_4c50efdd_store15.mp4"
    result = {
        "source_name": source,
        "source_type": "file",
        "width": 64,
        "height": 48,
        "video_fps": 10,
        "video_duration_sec": 1,
        "processed_frames": 2,
        "total_frames": 4,
        "started_at": "—",
        "finished_at": "—",
        "processing_time_sec": 1,
        "compute_time_sec": 1,
        "avg_processing_fps": 2,
        "algorithm_fps": 2,
        "device": "cpu",
        "total_detections": 1,
        "unique_tracks": 1,
        "people": 1,
        "vehicles": 0,
        "cars": 0,
        "motorcycles": 0,
        "buses_trucks": 0,
        "crossing_total": 0,
        "settings": {"conf": 0.35, "imgsz": 640, "classes": ["person"], "all_classes": False},
    }
    assert report_source_label(result) == "store15.mp4"
    lines = report_paragraphs(result)
    source_line = next(line for line in lines if line.startswith("المصدر"))
    assert "store15.mp4" in source_line
    assert "secret-uploads" not in source_line
    assert any(line.startswith("عتبة الثقة:") for line in lines)
    assert any(line.startswith("حجم الإدخال:") for line in lines)
    assert any(line.startswith("الفئات:") for line in lines)
    wrapped = wrap_logical_line(
        "عتبة الثقة: 0.35، حجم الإدخال: 640، الفئات: " + "، ".join(["شخص"] * 40),
        width=80,
        measure=len,
    )
    assert len(wrapped) > 1
    assert all(not line.startswith(":") for line in wrapped)


def test_pie_is_hidden_for_a_single_class():
    assert class_pie({"unique_counts": {"person": 4}}) is None
    assert class_pie({"unique_counts": {"person": 2, "car": 1}}) is not None


def test_counting_line_changes_pixels_between_the_endpoints():
    frame = np.zeros((40, 80, 3), dtype=np.uint8)
    drawn = draw_counting_line(frame, 0.1, 0.5, 0.9, 0.5)
    assert drawn.shape == frame.shape
    assert int(drawn.sum()) > 0
    assert int(frame.sum()) == 0
    assert not np.array_equal(drawn[20, 40], frame[20, 40])


def test_saved_media_is_newest_first_and_pairs_a_report(tmp_path: Path):
    videos = tmp_path / "videos"
    reports = tmp_path / "reports"
    videos.mkdir()
    reports.mkdir()
    older = videos / "processed_old.mp4"
    newer = videos / "processed_new.mp4"
    older.write_bytes(b"a")
    newer.write_bytes(b"b")
    report = reports / "report_new.pdf"
    report.write_bytes(b"p")
    import os

    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    os.utime(report, (1_800_000_100, 1_800_000_100))
    items, orphans = list_saved_media(videos, reports)
    assert [item["video"].name for item in items] == ["processed_new.mp4", "processed_old.mp4"]
    assert items[0]["report"] == report
    assert items[1]["report"] is None
    assert orphans == []


def test_sample_download_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "sample_traffic.mp4"
    calls = {"count": 0}

    class Body:
        headers: dict[str, str] = {}

        def read(self, size: int = -1) -> bytes:
            return b"\x00\x00video-bytes" if size else b""

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def open_url(*_args, **_kwargs):
        calls["count"] += 1
        return Body()

    monkeypatch.setattr("modules.sample_media.urllib.request.urlopen", open_url)
    monkeypatch.setattr("modules.sample_media.MIN_SAMPLE_BYTES", 8)
    monkeypatch.setattr("modules.sample_media.MAX_SAMPLE_BYTES", 10_000)
    # The fake body above is too small for the real reader loop; write a ready file instead.
    target.write_bytes(b"v" * 32)
    first = ensure_traffic_sample(target)
    second = ensure_traffic_sample(target)
    assert first == second == target
    assert calls["count"] == 0
    assert list(tmp_path.glob("*.mp4")) == [target]


def test_accurate_preset_warns_when_its_weights_are_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr("ui.presets.MODELS_DIR", tmp_path)
    message = unavailable_preset_message("accurate")
    assert message is not None
    assert "yolo11s.pt" in message
    assert "دقة عالية" in message
    (tmp_path / "yolo11s.pt").write_bytes(b"weights")
    assert unavailable_preset_message("accurate") is None


def test_live_block_is_for_a_running_or_paused_job():
    assert job_is_active(None) is False
    assert job_is_active(type("Job", (), {"status": "running"})()) is True
    assert job_is_active(type("Job", (), {"status": "paused"})()) is True
    assert job_is_active(type("Job", (), {"status": "finished"})()) is False


def _home_alias_script():
    import streamlit as st

    from ui.navigation import attach_home_alias, build_pages

    pages = attach_home_alias(build_pages())
    flat = pages[""]
    st.session_state.alias_paths = [page._url_path for page in flat]
    st.session_state.alias_hidden = [page.visibility for page in flat]
    st.session_state.alias_default = [bool(page._default) for page in flat]


def test_home_alias_is_hidden_at_slash_home():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_home_alias_script, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert list(app.session_state.alias_paths[:4]) == ["", "analysis", "reports", "lab"]
    assert list(app.session_state.alias_paths)[-1] == "home"
    assert list(app.session_state.alias_hidden)[-1] == "hidden"
    assert list(app.session_state.alias_default)[0] is True
    assert list(app.session_state.alias_default)[-1] is False


def _switch(app, url_path: str):
    matches = [
        page_hash
        for page_hash, info in app._registered_pages.items()
        if info.get("url_pathname") == url_path and not info.get("is_hidden")
    ]
    if not matches and url_path == "":
        matches = [
            page_hash
            for page_hash, info in app._registered_pages.items()
            if info.get("is_default")
        ]
    assert matches, {key: value.get("url_pathname") for key, value in app._registered_pages.items()}
    app._page_hash = matches[0]
    return app.run()


def test_preset_navigation_keeps_widget_values_in_the_app():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=90)
    app.run()
    assert not app.exception, app.exception
    _switch(app, "analysis")
    assert not app.exception, app.exception
    classes = next(item for item in app.multiselect if item.label == "الفئات المطلوب كشفها")
    line = next(item for item in app.checkbox if item.label == "تفعيل خط العد الافتراضي")
    trails = next(item for item in app.checkbox if item.label == "إظهار المسارات")
    track = next(item for item in app.checkbox if item.label == "إظهار رقم التتبع")
    chosen = list(classes.value)
    assert chosen
    assert line.value is True
    assert trails.value is True
    assert track.value is True
    next(item for item in app.sidebar.button if item.label == "سريع").click()
    app.run()
    assert not app.exception, app.exception
    _switch(app, "reports")
    assert not app.exception, app.exception
    _switch(app, "analysis")
    assert not app.exception, app.exception
    classes = next(item for item in app.multiselect if item.label == "الفئات المطلوب كشفها")
    line = next(item for item in app.checkbox if item.label == "تفعيل خط العد الافتراضي")
    trails = next(item for item in app.checkbox if item.label == "إظهار المسارات")
    track = next(item for item in app.checkbox if item.label == "إظهار رقم التتبع")
    assert list(classes.value) == chosen
    assert line.value is True
    assert trails.value is True
    assert track.value is True
    assert app.session_state.settings["classes"] == chosen
    assert app.session_state.settings["frame_stride"] == 2
