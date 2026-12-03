"""Regression tests for the security, lifecycle, and resource-audit fixes."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import MODELS_DIR, SAMPLE_TRAFFIC_URL, default_settings
from modules.datatypes import Detection
from modules.detector import get_detector, resolve_model_path
from modules.errors import CameraError, ModelPathError, VideoOpenError
from modules.motion_analysis import MotionAnalyzer, detect_line_crossing
from modules.object_counter import ObjectCounter
from modules.pipeline import FramePipeline
from modules.sample_media import MAX_SAMPLE_BYTES, download_traffic_sample, generate_motion_sample
from modules.text_render import arabic_font_path, draw_hud
from modules.video_processor import (
    StreamProcessor,
    enforce_directory_cap,
    open_ip_camera,
    open_writer,
    redact_stream_url,
    save_upload,
    validate_stream_url,
)
from ui.runner import isolated_settings
from views.reports import preview_detections_frame


class MovingCar:
    def __init__(self) -> None:
        self.n = 0
        self.last_device = "cpu"

    def detect(self, frame, *, conf, iou, class_names, imgsz, prefer_gpu=False):
        _ = (conf, iou, class_names, imgsz, prefer_gpu)
        self.n += 1
        return [Detection((8, 8, 30, 24), 0.9, 2, "car")]

    def class_name(self, class_id):
        return "car"


class _Closable:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_model_path_rejects_traversal_and_outside_files(tmp_path: Path):
    outside = tmp_path / "yolo11n.pt"
    outside.write_bytes(b"not a model")
    with pytest.raises(ModelPathError):
        resolve_model_path("../yolo11n.pt")
    with pytest.raises(ModelPathError):
        resolve_model_path(outside)
    with pytest.raises(ModelPathError):
        resolve_model_path("models/../../yolo11n.pt")
    with pytest.raises(ModelPathError):
        resolve_model_path("custom-weights.pt")
    with pytest.raises(ModelPathError):
        get_detector("/tmp/yolo11n.pt")
    resolved = resolve_model_path("yolo11n.pt")
    assert resolved == MODELS_DIR.resolve() / "yolo11n.pt"
    nested = resolve_model_path(Path("models") / "yolo11s.pt")
    assert nested == MODELS_DIR.resolve() / "yolo11s.pt"


def test_save_upload_streams_dedupes_and_uses_unique_names(tmp_path: Path):
    payload = b"video-bytes" * 20

    class Chunked:
        def __init__(self, data: bytes) -> None:
            self._buffer = io.BytesIO(data)
            self.reads = 0

        def seek(self, pos: int) -> None:
            self._buffer.seek(pos)

        def read(self, size: int) -> bytes:
            self.reads += 1
            return self._buffer.read(size)

    streamed = Chunked(payload)
    first = save_upload(streamed, "../../etc/passwd.mp4", tmp_path, chunk_size=16)
    assert streamed.reads > 1
    assert first.parent.resolve() == tmp_path.resolve()
    assert ".." not in first.parts
    again = save_upload(payload, "other-name.mp4", tmp_path, chunk_size=16)
    assert again == first
    other = save_upload(b"different-video", "other-name.mp4", tmp_path, chunk_size=16)
    assert other != first
    assert other.exists() and first.exists()
    assert first.name != other.name
    with pytest.raises(VideoOpenError):
        save_upload(b"", "empty.mp4", tmp_path)


def test_retention_keeps_protected_files_and_gitkeep(tmp_path: Path):
    gitkeep = tmp_path / ".gitkeep"
    gitkeep.write_text("")
    old = tmp_path / "old.mp4"
    keep = tmp_path / "keep.mp4"
    old.write_bytes(b"o" * 80)
    keep.write_bytes(b"k" * 80)
    past = time.time() - 10_000
    os.utime(old, (past, past))
    os.utime(keep, (past, past))
    removed = enforce_directory_cap(
        tmp_path,
        max_bytes=100,
        max_age_seconds=None,
        protected={keep.resolve()},
    )
    assert old in removed or not old.exists()
    assert keep.exists()
    assert gitkeep.exists()


def test_processor_pause_resume_and_settings_snapshot(tmp_path: Path):
    video = generate_motion_sample(tmp_path / "motion.avi", width=96, height=64, frames=8, fps=10)
    settings = default_settings()
    settings["conf"] = 0.22
    settings["classes"] = ["car"]
    settings["all_classes"] = True
    settings["show_bg"] = False
    settings["show_flow"] = False
    settings["show_heatmap"] = False
    processor = StreamProcessor(video, settings, "file", detector=MovingCar())
    try:
        settings["conf"] = 0.95
        settings["classes"].append("dog")
        assert processor.settings["conf"] == 0.22
        assert processor.settings["classes"] == ["car"]
        assert processor.process_chunk(2) is False
        seen = processor.frame_idx
        processor.pause()
        assert processor.status == "paused"
        assert processor.process_chunk(4) is False
        assert processor.frame_idx == seen
        processor.resume()
        assert processor.status == "running"
        while processor.status == "running":
            processor.process_chunk(4)
        result = processor.build_result()
        assert "heatmap" not in result
        assert result["processed_frames"] == 8
        processor.close()
        processor.close()
    finally:
        processor.close()


def test_processor_init_failure_releases_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = generate_motion_sample(tmp_path / "motion.avi", width=64, height=48, frames=4, fps=8)
    opened = []
    real_capture = __import__("cv2").VideoCapture

    def wrapped(*args, **kwargs):
        capture = real_capture(*args, **kwargs)
        opened.append(capture)
        return capture

    real_open = open

    def fail_csv(path, *args, **kwargs):
        if str(path).endswith(".csv"):
            raise OSError("disk full")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("modules.video_processor.cv2.VideoCapture", wrapped)
    monkeypatch.setattr("builtins.open", fail_csv)
    with pytest.raises(OSError):
        StreamProcessor(video, default_settings(), "file", detector=MovingCar())
    assert opened
    assert all(not capture.isOpened() for capture in opened)


def test_open_writer_removes_partial_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def dead_writer(path, *_args):
        Path(path).write_bytes(b"partial")

        class Writer:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                return None

        return Writer()

    monkeypatch.setattr("modules.video_processor.cv2.VideoWriter", dead_writer)
    with pytest.raises(VideoOpenError):
        open_writer(tmp_path / "clip.mp4", 25, 32, 24)
    assert list(tmp_path.iterdir()) == []


def test_isolated_settings_do_not_follow_later_edits():
    settings = default_settings()
    settings["chunk_size"] = 4
    snapshot = isolated_settings(settings)
    settings["chunk_size"] = 9
    settings["classes"].append("zebra")
    assert snapshot["chunk_size"] == 4
    assert "zebra" not in snapshot["classes"]


def test_rtsp_credentials_are_redacted_and_metadata_hosts_rejected():
    raw = "rtsp://user:s3cret@10.0.0.8:554/live"
    redacted = redact_stream_url(raw)
    assert redacted == "rtsp://10.0.0.8:554/live"
    assert "s3cret" not in redacted
    processor = StreamProcessor.__new__(StreamProcessor)
    processor.source_type = "ip"
    processor.source = raw
    assert processor._source_label() == redacted
    with pytest.raises(CameraError):
        validate_stream_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(CameraError):
        validate_stream_url(r"file://C:\secret")
    assert validate_stream_url(raw).startswith("rtsp://")


def test_ffmpeg_options_are_restored(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "original")

    def fake_capture(_url, _api):
        assert os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"].startswith("rtsp_transport")

        class Capture:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                return None

        return Capture()

    monkeypatch.setattr("modules.video_processor.cv2.VideoCapture", fake_capture)
    with pytest.raises(CameraError):
        open_ip_camera("rtsp://10.0.0.8:554/live")
    assert os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "original"


def test_line_crossing_counts_a_center_that_lands_on_the_line():
    line = ((0.0, 100.0), (200.0, 100.0))
    assert detect_line_crossing((50.0, 80.0), (50.0, 100.0), line) == "down"
    assert detect_line_crossing((50.0, 100.0), (50.0, 140.0), line) == "down"
    assert detect_line_crossing((10.0, 40.0), (40.0, 40.0), line) is None
    analyzer = MotionAnalyzer()
    analyzer.update(7, (50.0, 80.0), 0.0, 1, "person", line)
    _direction, crossed = analyzer.update(7, (50.0, 100.0), 0.2, 2, "person", line)
    assert crossed == "down"
    assert analyzer.crossing_counts["down"] == 1


def test_live_timestamps_collapse_ui_stalls():
    pipeline = FramePipeline(
        default_settings(),
        fps=25,
        width=32,
        height=32,
        source_type="webcam",
        detector=MovingCar(),
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 1, wall_time=1_000.0, collapse_stall=True)
    pipeline.process_frame(frame, 2, wall_time=1_000.20, collapse_stall=False)
    pipeline.process_frame(frame, 3, wall_time=1_005.20, collapse_stall=True)
    assert pipeline._media_time == pytest.approx(0.20 + (1 / 25), abs=0.01)


def test_timeline_and_idle_tracks_stay_bounded():
    counter = ObjectCounter(max_timeline=8, max_seen=2, idle_frames=5)
    for index in range(40):
        counter.observe_track(index, "car", frame_idx=index)
        counter.add_timeline(index, index / 10.0, 1)
    assert len(counter.timeline) <= 8
    assert counter.unique_total == 40
    assert len(counter._seen) <= 2
    analyzer = MotionAnalyzer(max_active_tracks=2, idle_frames=5)
    analyzer.update(1, (0.0, 0.0), 0.0, 1, "car", None)
    analyzer.update(2, (5.0, 0.0), 0.1, 2, "person", None)
    analyzer.update(3, (9.0, 1.0), 0.2, 30, "bus", None)
    assert 1 not in analyzer.first_center
    assert 3 in analyzer.first_center
    assert sum(analyzer.direction_counts().values()) >= 2


def test_job_registry_closes_stale_and_disconnected_sessions(monkeypatch: pytest.MonkeyPatch):
    from ui import jobs

    jobs.reset_jobs_for_tests()
    stale = _Closable()
    gone = _Closable()
    current = _Closable()
    jobs._JOBS["stale"] = jobs._JobEntry(stale)
    jobs._JOBS["stale"].touched = time.monotonic() - 5_000
    jobs._JOBS["gone"] = jobs._JobEntry(gone)
    jobs._JOBS["current"] = jobs._JobEntry(current)
    monkeypatch.setattr(jobs, "_active_session_ids", lambda: {"current"})
    monkeypatch.setattr(jobs, "session_key", lambda: "current")
    closed = jobs.cleanup_stale_jobs(ttl=30)
    assert closed >= 2
    assert stale.closed and gone.closed
    assert current.closed is False
    assert jobs.get_job() is None or "current" in jobs._JOBS
    jobs.reset_jobs_for_tests()


def test_sample_download_streams_and_is_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert "/raw/master/" not in SAMPLE_TRAFFIC_URL
    assert "57978890822836f2b4743852f04f62fc511757e4" in SAMPLE_TRAFFIC_URL

    class Large:
        headers = {"Content-Length": str(MAX_SAMPLE_BYTES + 1)}

        def read(self, _size: int = -1) -> bytes:
            raise AssertionError("the body should not be read")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr("modules.sample_media.urllib.request.urlopen", lambda *_args, **_kwargs: Large())
    with pytest.raises(RuntimeError):
        download_traffic_sample(tmp_path / "big.mp4")
    assert not (tmp_path / "big.mp4").exists()

    payload = b"\x00\x00not-html" + (b"v" * 64)

    class Body:
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self._buffer = io.BytesIO(payload)

        def read(self, size: int = -1) -> bytes:
            return self._buffer.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr("modules.sample_media.urllib.request.urlopen", lambda *_args, **_kwargs: Body())
    monkeypatch.setattr("modules.sample_media.MIN_SAMPLE_BYTES", 10)
    monkeypatch.setattr("modules.sample_media.MAX_SAMPLE_BYTES", 40)
    with pytest.raises(RuntimeError):
        download_traffic_sample(tmp_path / "over.mp4")
    assert not (tmp_path / "over.mp4").exists()
    assert not list(tmp_path.glob("*.part"))

    monkeypatch.setattr("modules.sample_media.MAX_SAMPLE_BYTES", 10_000)
    saved = download_traffic_sample(tmp_path / "ok.mp4")
    assert saved.read_bytes() == payload


def test_detections_preview_is_bounded(tmp_path: Path):
    path = tmp_path / "detections.csv"
    pd.DataFrame({"frame": range(500)}).to_csv(path, index=False, encoding="utf-8-sig")
    preview = preview_detections_frame(path, 300)
    assert len(preview) == 300


def test_missing_font_does_not_crash(monkeypatch: pytest.MonkeyPatch):
    import modules.text_render as text_render

    monkeypatch.setattr(text_render, "FONT_CANDIDATES", (Path("/missing/font.ttf"),))
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    assert arabic_font_path() is None
    assert draw_hud(frame, ["مرحبا"]) is frame


def _smoke_home():
    from ui.state import init_state
    from views.home import render

    init_state()
    render()


def _smoke_video():
    from ui.state import init_state
    from views.video_analysis import render

    init_state()
    render()


def _smoke_camera():
    from ui.state import init_state
    from views.live_camera import render

    init_state()
    render()


def _smoke_motion():
    from ui.state import init_state
    from views.motion_analysis import render

    init_state()
    render()


def _smoke_reports():
    from ui.state import init_state
    from views.reports import render

    init_state()
    render()


def _smoke_dip():
    from ui.state import init_state
    from views.image_processing import render

    init_state()
    render()


def _smoke_compare():
    from ui.state import init_state
    from views.comparison import render

    init_state()
    render()


def _smoke_about():
    from ui.state import init_state
    from views.about import render

    init_state()
    render()


def test_streamlit_pages_smoke():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    for script in (
        _smoke_home,
        _smoke_video,
        _smoke_camera,
        _smoke_motion,
        _smoke_reports,
        _smoke_dip,
        _smoke_compare,
        _smoke_about,
    ):
        app = AppTest.from_function(script, default_timeout=60)
        app.run()
        assert not app.exception, script.__name__

    entry = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60)
    entry.run()
    assert not entry.exception
