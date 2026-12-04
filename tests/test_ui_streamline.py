"""Tests for the four-page shell, simplified settings, and missing-file guards."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config import default_settings
from modules.detector import model_choices
from modules.system_info import probe_compute_status, storage_counts
from ui.downloads import existing_file
from ui.navigation import PAGE_SPECS
from ui.runner import SETTINGS_LOCKED_NOTE, start_disabled
from views.analysis import list_uploaded_videos


class _PausedJob:
    status = "paused"
    source_type = "file"
    processed = 2
    frame_idx = 2
    last_annotated = None
    last_mask = None
    last_flow = None
    settings = {"chunk_size": 1}

    def live_stats(self, include_history: bool = False) -> dict:
        _ = include_history
        return {
            "total_frames": 8,
            "processed_frames": 2,
            "has_analysis": True,
            "total_detections": 3,
            "unique_tracks": 1,
            "people": 0,
            "vehicles": 1,
            "cars": 1,
            "motorcycles": 0,
            "buses_trucks": 0,
            "crossing_total": 0,
            "avg_processing_fps": 2.0,
            "processing_time_sec": 1.0,
        }


def test_start_stays_disabled_while_a_job_is_active():
    assert start_disabled(ready=True, running=False, paused=False) is False
    assert start_disabled(ready=False, running=False, paused=False) is True
    assert start_disabled(ready=True, running=True, paused=False) is True
    assert start_disabled(ready=True, running=False, paused=True) is True
    assert start_disabled(ready=True, running=True, paused=True) is True


def test_existing_file_requires_a_real_file(tmp_path: Path):
    present = tmp_path / "frame.jpg"
    present.write_bytes(b"jpeg")
    assert existing_file(None) is None
    assert existing_file("") is None
    assert existing_file(tmp_path / "missing.png") is None
    assert existing_file(present) == present
    assert existing_file(str(present)) == present


def test_storage_counts_skip_gitkeep_and_hidden_files(tmp_path: Path):
    uploads = tmp_path / "uploads"
    videos = tmp_path / "videos"
    reports = tmp_path / "reports"
    for folder in (uploads, videos, reports):
        folder.mkdir()
        (folder / ".gitkeep").write_text("")
    (uploads / "clip.mp4").write_bytes(b"v")
    (uploads / "notes.txt").write_text("no")
    (uploads / ".content-index.json").write_text("{}")
    (videos / "processed.mp4").write_bytes(b"p")
    (reports / "session.pdf").write_bytes(b"r")
    (reports / ".gitkeep").write_text("")
    counts = storage_counts(uploads, videos, reports)
    assert counts == {"videos": 2, "reports": 1}


def test_uploaded_videos_are_newest_first(tmp_path: Path):
    older = tmp_path / "older.avi"
    newer = tmp_path / "newer.mp4"
    older.write_bytes(b"a")
    newer.write_bytes(b"b")
    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / "ignore.txt").write_text("x")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    assert list_uploaded_videos(tmp_path) == [newer.resolve(), older.resolve()]


def test_compute_probe_is_cached():
    probe_compute_status.cache_clear()
    first = probe_compute_status()
    second = probe_compute_status()
    assert first == second
    assert first["label"] in {"CPU", "GPU"}
    assert probe_compute_status.cache_info().hits >= 1
    probe_compute_status.cache_clear()


def _navigation_script():
    import streamlit as st

    from ui.navigation import NAV_PAGES, build_pages

    pages = build_pages()
    flat = [page for group in pages.values() for page in group]
    st.session_state.nav_keys = list(NAV_PAGES)
    st.session_state.nav_titles = [page.title for page in flat]
    st.session_state.nav_paths = [page._url_path for page in flat]
    st.session_state.nav_defaults = [bool(page._default) for page in flat]


def test_navigation_has_four_pages():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    assert [item[0] for item in PAGE_SPECS] == ["home", "analysis", "reports", "lab"]
    assert [item[1] for item in PAGE_SPECS] == [
        "الرئيسية",
        "التحليل",
        "التقارير",
        "مختبر المعالجة",
    ]
    app = AppTest.from_function(_navigation_script, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert list(app.session_state.nav_keys) == ["home", "analysis", "reports", "lab"]
    assert list(app.session_state.nav_titles) == [
        "الرئيسية",
        "التحليل",
        "التقارير",
        "مختبر المعالجة",
    ]
    assert list(app.session_state.nav_paths) == ["", "analysis", "reports", "lab"]
    assert list(app.session_state.nav_defaults) == [True, False, False, False]


def _render_settings():
    from ui.settings_panel import render_settings
    from ui.state import init_state

    init_state()
    render_settings()


def _paused_runner():
    from ui.runner import render_runner
    from ui.state import init_state

    init_state()
    render_runner("file", "clip.mp4", ready=True, key_prefix="paused")


def _home_with_result():
    import streamlit as st

    from ui.state import init_state
    from views.home import render

    init_state()
    st.session_state.result = {
        "has_analysis": True,
        "source_type": "file",
        "total_detections": 4,
        "unique_tracks": 2,
        "people": 1,
        "vehicles": 1,
        "cars": 1,
        "motorcycles": 1,
        "buses_trucks": 0,
        "crossing_total": 1,
        "avg_processing_fps": 3.0,
        "processing_time_sec": 2.0,
        "heatmap_png": "/tmp/intelligent-tracking-missing-heatmap.png",
        "snapshot": "/tmp/intelligent-tracking-missing-snapshot.jpg",
    }
    render()


def _reports_missing_files():
    import streamlit as st

    from ui.state import init_state
    from views.reports import render

    init_state()
    st.session_state.result = {
        "has_analysis": True,
        "source_type": "file",
        "total_detections": 1,
        "unique_tracks": 1,
        "people": 1,
        "vehicles": 0,
        "cars": 0,
        "motorcycles": 0,
        "buses_trucks": 0,
        "crossing_total": 0,
        "avg_processing_fps": 1.0,
        "processing_time_sec": 1.0,
        "heatmap_png": "/tmp/intelligent-tracking-missing-heatmap.png",
        "snapshot": "/tmp/intelligent-tracking-missing-snapshot.jpg",
        "output_video": "/tmp/intelligent-tracking-missing-video.mp4",
    }
    render()


def test_simplified_settings_keep_every_key():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_render_settings, default_timeout=60)
    app.run()
    assert not app.exception
    assert any(item.label == "النموذج" for item in app.selectbox)
    assert any(item.label == "عتبة الثقة" for item in app.slider)
    assert any(item.label == "الفئات المطلوب كشفها" for item in app.multiselect)
    assert any(item.label == "تفعيل خط العد الافتراضي" for item in app.checkbox)
    expander = next(item for item in app.expander if item.label == "إعدادات متقدمة")
    assert expander.proto.expanded is False
    assert any(item.label == "عتبة التقاطع (IoU)" for item in app.slider)
    model = next(item for item in app.selectbox if item.label == "النموذج")
    assert [Path(option).name for option in model.options] == [Path(path).name for path in model_choices()]

    next(item for item in app.slider if item.label == "عتبة الثقة").set_value(0.55)
    next(item for item in app.slider if item.label == "عتبة التقاطع (IoU)").set_value(0.60)
    next(item for item in app.checkbox if item.label == "تفعيل خط العد الافتراضي").set_value(False)
    app.run()
    assert not app.exception
    settings = app.session_state.settings
    assert settings["conf"] == pytest.approx(0.55)
    assert settings["iou"] == pytest.approx(0.60)
    assert settings["line_enabled"] is False
    for key in default_settings():
        assert key in settings


def test_start_button_disabled_while_paused(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("ui.runner.get_job", lambda: _PausedJob())
    app = AppTest.from_function(_paused_runner, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    start = next(item for item in app.button if item.label == "بدء")
    resume = next(item for item in app.button if item.label == "استئناف")
    assert start.disabled is True
    assert resume.disabled is False
    assert any(SETTINGS_LOCKED_NOTE in str(item.value) for item in app.caption)


def test_home_summary_skips_charts_and_heatmap():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_home_with_result, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    labels = [item.label for item in app.button]
    assert "عرض التقرير الكامل" in labels
    assert labels.count("ابدأ الآن  ←") == 3
    assert not any("عينة" in label or "اصطناعي" in label for label in labels)
    metric_labels = [item.label for item in app.metric]
    assert "إجمالي الاكتشافات" in metric_labels
    assert "عبور الخط" in metric_labels
    assert "الدراجات النارية" not in metric_labels
    assert list(app.get("plotly_chart")) == []
    assert list(app.image) == []
    markdown = "\n".join(str(item.value) for item in app.markdown)
    assert "حول المشروع" in markdown
    assert "yolo11n.pt" in markdown
    assert "فيديوهات محفوظة" in markdown


def test_reports_guard_missing_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    videos = tmp_path / "videos"
    reports = tmp_path / "reports"
    videos.mkdir()
    reports.mkdir()
    monkeypatch.setattr("views.reports.VIDEOS_DIR", videos)
    monkeypatch.setattr("views.reports.REPORTS_DIR", reports)
    app = AppTest.from_function(_reports_missing_files, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert list(app.image) == []
    assert list(app.get("video")) == []
