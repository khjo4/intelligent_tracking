"""Live frame placement and per-frame runner updates."""

from __future__ import annotations

import numpy as np
import pytest

from ui.runner import advance_live_chunk, frame_layout, hide_source_preview, paint_then_advance


class _StepJob:
    def __init__(self, *, annotated=None, finish_at: int = 99, status: str = "running") -> None:
        self.status = status
        self.last_annotated = annotated
        self.calls: list[int] = []
        self.finish_at = finish_at
        self.processed = 0

    def process_chunk(self, steps: int) -> bool:
        self.calls.append(int(steps))
        self.processed += 1
        self.last_annotated = f"frame-{self.processed}"
        if self.processed >= self.finish_at:
            self.status = "finished"
            return True
        return False


def test_frame_layout_is_full_width_until_a_side_view_exists():
    assert frame_layout(False, False, False) == "empty"
    assert frame_layout(True, False, False) == "full"
    assert frame_layout(False, True, False) == "full"
    assert frame_layout(True, True, False) == "split"
    assert frame_layout(True, False, True) == "split"
    assert frame_layout(True, True, True) == "split"


def test_source_preview_hides_only_for_the_active_file_job():
    assert hide_source_preview(None) is False
    assert hide_source_preview(type("Job", (), {"status": "running", "source_type": "webcam"})()) is False
    assert hide_source_preview(type("Job", (), {"status": "finished", "source_type": "file"})()) is False
    assert hide_source_preview(type("Job", (), {"status": "running", "source_type": "file"})()) is True
    assert hide_source_preview(type("Job", (), {"status": "paused", "source_type": "file"})()) is True


def test_live_chunk_steps_one_frame_and_keeps_the_previous_picture():
    job = _StepJob(annotated="previous", finish_at=3)
    seen: list[object] = []
    finished = paint_then_advance(job, 5, lambda current: seen.append(current.last_annotated))
    assert finished is True
    assert job.calls == [1, 1, 1]
    assert seen == ["previous", "frame-1", "frame-2", "frame-3"]


def test_live_chunk_stops_when_the_job_is_not_running():
    job = _StepJob(status="paused")
    seen: list[object] = []
    assert advance_live_chunk(job, 4, lambda current: seen.append(current)) is False
    assert job.calls == []
    assert seen == []


def _stats(processed: int) -> dict:
    return {
        "total_frames": 8,
        "processed_frames": processed,
        "has_analysis": True,
        "total_detections": 1,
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


class _PausedFrame:
    status = "paused"
    source_type = "file"
    processed = 2
    frame_idx = 2
    last_annotated = np.zeros((8, 8, 3), dtype=np.uint8)
    last_mask = None
    last_flow = None
    settings = {"chunk_size": 3}

    def live_stats(self, include_history: bool = False) -> dict:
        _ = include_history
        return _stats(self.processed)


class _RunningFrames:
    def __init__(self) -> None:
        self.status = "running"
        self.source_type = "file"
        self.processed = 0
        self.frame_idx = 0
        self.last_annotated = np.zeros((8, 8, 3), dtype=np.uint8)
        self.last_mask = None
        self.last_flow = None
        self.settings = {"chunk_size": 4}
        self.calls: list[int] = []

    def process_chunk(self, steps: int) -> bool:
        self.calls.append(int(steps))
        self.processed += 1
        self.frame_idx = self.processed
        self.last_annotated = np.full((8, 8, 3), self.processed, dtype=np.uint8)
        if self.processed >= 3:
            self.status = "finished"
            return True
        return False

    def live_stats(self, include_history: bool = False) -> dict:
        _ = include_history
        return _stats(self.processed)

    def build_result(self) -> dict:
        return {"has_analysis": True, "source_type": "file", "processed_frames": self.processed}


def _node_kinds(app) -> list[str]:
    return [getattr(node, "type", "") for node in app]


def _render_paused():
    from ui.runner import render_runner
    from ui.state import init_state

    init_state()
    render_runner("file", "clip.mp4", ready=True, key_prefix="paused")


def _render_running():
    from ui.runner import render_runner
    from ui.state import init_state

    init_state()
    render_runner("file", "clip.mp4", ready=True, key_prefix="run")


def _render_analysis():
    from ui.state import init_state
    from views.analysis import render

    init_state()
    render()


def _render_video_source():
    from ui.state import init_state
    from views.analysis import _render_video_source

    init_state()
    _render_video_source()


def test_paused_monitor_shows_the_frame_above_the_metrics(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("ui.runner.get_job", lambda: _PausedFrame())
    app = AppTest.from_function(_render_paused, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert list(app.get("spinner")) == []
    assert any("الإطار المعالج" in caption for image in app.image for caption in image.captions)
    kinds = _node_kinds(app)
    assert kinds.index("progress") < kinds.index("image") < kinds.index("metric")


def test_running_job_refreshes_one_frame_at_a_time(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    job = _RunningFrames()
    monkeypatch.setattr("ui.runner.get_job", lambda: job)
    app = AppTest.from_function(_render_running, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert job.calls == [1, 1, 1]
    assert list(app.get("spinner")) == []
    assert any("الإطار المعالج" in caption for image in app.image for caption in image.captions)
    assert any(item.value == "اكتملت المعالجة" for item in app.success)


def test_original_preview_is_skipped_while_the_file_job_is_active(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(
        "views.analysis.get_job",
        lambda: type("Job", (), {"status": "running", "source_type": "file"})(),
    )
    hidden = AppTest.from_function(_render_video_source, default_timeout=60)
    hidden.run()
    assert not hidden.exception, hidden.exception
    assert all(item.label != "معاينة الفيديو الأصلي" for item in hidden.expander)

    monkeypatch.setattr("views.analysis.get_job", lambda: None)
    shown = AppTest.from_function(_render_video_source, default_timeout=60)
    shown.run()
    assert not shown.exception, shown.exception
    assert any(item.label == "معاينة الفيديو الأصلي" for item in shown.expander)


def test_camera_tab_uses_the_laptop_webcam_only():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_render_analysis, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    labels = [item.label for item in app.button]
    assert "فحص الكاميرات" not in labels
    assert "اختبار الكاميرا المحددة" not in labels
    assert "اختبار اتصال البث" not in labels
    assert all(item.label != "مصدر الكاميرا" for item in app.get("radio"))
    assert all(item.label != "رقم الكاميرا" for item in app.selectbox)
    assert all(item.label != "عنوان البث" for item in app.get("text_input"))
    assert any(str(item.value) == "تستخدم كاميرا اللابتوب مباشرة." for item in app.caption)
    start = next(item for item in app.button if item.key == "webcam_start")
    assert start.disabled is False
