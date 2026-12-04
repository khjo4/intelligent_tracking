"""Counting, crossing direction, font layout, and the Fast preset."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import MIN_CONSECUTIVE_FRAMES, MIN_TRACK_OBSERVATIONS
from modules.motion_analysis import MotionAnalyzer, crossing_motion, detect_line_crossing, line_orientation
from modules.object_counter import ObjectCounter
from modules.text_render import load_font
from modules.tracker import scaled_lost_track_buffer, tracker_options
from modules.video_processor import ensure_browser_mp4
from ui.presets import preset_by_id, resolved_values


def _observe(counter: ObjectCounter, track_id: int, labels: list[str]) -> None:
    for index, label in enumerate(labels, start=1):
        counter.observe_track(track_id, label, frame_idx=index)


def test_majority_class_is_used_instead_of_the_first_frame():
    mixed = ObjectCounter()
    _observe(mixed, 1, ["person"] * 13 + ["bicycle"] * 25)
    _observe(mixed, 2, ["dog"] * 4 + ["person"] * 50)
    assert mixed.majority_class(1) == "bicycle"
    assert mixed.majority_class(2) == "person"
    assert mixed.class_counts["bicycle"] == 1
    assert mixed.class_counts["person"] == 1
    assert mixed.class_counts.get("dog", 0) == 0
    assert mixed.summary()["people"] == 1
    assert mixed.summary()["bicycles"] == 1
    assert mixed.unique_total == 2


def test_short_tracks_are_not_counted_until_they_are_confirmed():
    counter = ObjectCounter()
    for frame in range(MIN_TRACK_OBSERVATIONS - 1):
        counter.observe_track(9, "car", frame_idx=frame)
    assert counter.is_confirmed(9) is False
    assert counter.unique_total == 0
    assert counter.class_counts.get("car", 0) == 0
    counter.observe_track(9, "car", frame_idx=MIN_TRACK_OBSERVATIONS)
    assert counter.is_confirmed(9) is True
    assert counter.unique_total == 1
    assert counter.class_counts["car"] == 1
    counter.observe_track(9, "car", frame_idx=MIN_TRACK_OBSERVATIONS + 1)
    assert counter.unique_total == 1


def test_unconfirmed_track_does_not_record_a_crossing():
    analyzer = MotionAnalyzer()
    line = ((0.0, 100.0), (200.0, 100.0))
    analyzer.update(4, (40.0, 80.0), 0.0, 1, "person", line)
    _direction, crossed = analyzer.update(4, (30.0, 130.0), 0.2, 2, "person", line)
    assert crossed is None
    assert analyzer.crossing_counts["down"] == 0
    assert analyzer.track_rows(0.0) == []


def test_crossing_direction_follows_the_line_normal():
    horizontal = ((0.0, 100.0), (200.0, 100.0))
    vertical = ((100.0, 0.0), (100.0, 200.0))
    assert line_orientation(horizontal) == "horizontal"
    assert line_orientation(vertical) == "vertical"
    # Mostly leftward, but the line is horizontal, so the normal is up/down.
    assert crossing_motion((50.0, 107.3), (42.5, 100.0), horizontal) == "up"
    assert detect_line_crossing((50.0, 110.0), (42.5, 90.0), horizontal) == "up"
    assert detect_line_crossing((50.0, 90.0), (57.5, 110.0), horizontal) == "down"
    assert detect_line_crossing((80.0, 40.0), (130.0, 48.0), vertical) == "right"
    assert detect_line_crossing((130.0, 40.0), (70.0, 55.0), vertical) == "left"


def test_font_loader_prefers_basic_layout_and_falls_back(monkeypatch: pytest.MonkeyPatch):
    from PIL import ImageFont

    calls: list[object] = []

    def recording(path, size=12, layout_engine=None):
        calls.append(layout_engine)
        return "font"

    monkeypatch.setattr(ImageFont, "truetype", recording)
    assert load_font("fonts/arabic.ttf", 22) == "font"
    assert calls == [ImageFont.Layout.BASIC]

    def rejecting(path, size=12, layout_engine=None):
        if layout_engine is not None:
            raise TypeError("layout engine is not supported")
        return "plain"

    monkeypatch.setattr(ImageFont, "truetype", rejecting)
    assert load_font("fonts/arabic.ttf", 18) == "plain"


def test_tracker_waits_for_consecutive_frames_and_scales_the_lost_buffer():
    options = tracker_options(lost_track_buffer=30, frame_rate=25)
    assert options["minimum_consecutive_frames"] == MIN_CONSECUTIVE_FRAMES == 3
    assert scaled_lost_track_buffer(30, 1) == 30
    assert scaled_lost_track_buffer(30, 2) == 60
    assert scaled_lost_track_buffer(30, 3) == 90


def test_fast_preset_skips_fewer_frames_and_says_so():
    fast = preset_by_id("fast")
    values = resolved_values("fast")
    assert values["imgsz"] == 480
    assert values["conf"] == pytest.approx(0.40)
    assert values["frame_stride"] == 2
    assert "يتخطى" in fast["help"]
    assert "يفوّت" in fast["help"]
    assert resolved_values("balanced")["frame_stride"] == 1
    assert resolved_values("balanced")["imgsz"] == 640


def test_h264_reencode_replaces_the_file_and_keeps_it_when_ffmpeg_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "processed.mp4"
    source.write_bytes(b"mpeg4")
    commands: list[list[str]] = []

    monkeypatch.setattr("modules.video_processor.is_browser_h264", lambda path: False)

    def succeed(command, **_kwargs):
        commands.append(list(command))
        Path(command[-1]).write_bytes(b"h264-video")

        class Result:
            returncode = 0
            stderr = b""

        return Result()

    monkeypatch.setattr("modules.video_processor.subprocess.run", succeed)
    monkeypatch.setattr("imageio_ffmpeg.get_ffmpeg_exe", lambda: "ffmpeg-bin", raising=False)
    import imageio_ffmpeg

    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", lambda: "ffmpeg-bin")
    produced = ensure_browser_mp4(source)
    assert produced == source
    assert produced.read_bytes() == b"h264-video"
    assert "libx264" in commands[0]
    assert "yuv420p" in commands[0]
    assert "+faststart" in commands[0]

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"keep-me")

    def fail(command, **_kwargs):
        raise OSError("ffmpeg missing")

    monkeypatch.setattr("modules.video_processor.subprocess.run", fail)
    assert ensure_browser_mp4(broken) == broken
    assert broken.read_bytes() == b"keep-me"
