"""Tests for classical vision, tracking logic, exports, and the full pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config import COCO_CLASS_NAMES, CLASS_NAMES_AR, default_settings
from modules.background_subtraction import BackgroundModels
from modules.comparison import compare_methods
from modules.contour_detection import find_regions
from modules.datatypes import Detection
from modules.heatmap import HeatmapAccumulator
from modules.image_filters import apply_filter, odd_kernel
from modules.morphology import apply_morphology
from modules.motion_analysis import (
    MotionAnalyzer,
    detect_line_crossing,
    estimate_direction,
    segments_intersect,
    speed_kmh,
    path_speed_px_per_sec,
)
from modules.object_counter import ObjectCounter
from modules.optical_flow import farneback_flow, lucas_kanade, to_gray
from modules.report_generator import generate_pdf_report, write_counts_csv
from modules.sample_media import generate_motion_sample
from modules.text_render import arabic_font_path
from modules.video_processor import StreamProcessor, probe_video, validate_stream_url
from modules.errors import CameraError


def test_every_coco_class_has_an_arabic_label():
    missing = [name for name in COCO_CLASS_NAMES if name not in CLASS_NAMES_AR]
    assert missing == []


def test_odd_kernel_and_median_removes_impulse():
    assert odd_kernel(4, 3, 31) % 2 == 1
    image = np.full((21, 21, 3), 80, dtype=np.uint8)
    image[10, 10] = 255
    filtered = apply_filter(image, "median", {"median_ksize": 3})
    assert filtered.shape == image.shape
    assert int(filtered[10, 10, 0]) < 200


def test_morphology_changes_foreground_area():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    eroded = apply_morphology(mask, "erode", 3)
    dilated = apply_morphology(mask, "dilate", 3)
    assert int(np.count_nonzero(eroded)) < int(np.count_nonzero(mask))
    assert int(np.count_nonzero(dilated)) > int(np.count_nonzero(mask))


def test_background_subtraction_sees_a_moving_object():
    models = BackgroundModels(history=20, var_threshold=8, detect_shadows=False)
    last = None
    for index in range(25):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        if index > 12:
            x = 10 + (index - 12) * 2
            frame[20:40, x : x + 12] = 255
        last = models.apply(frame, "MOG2", threshold=200)
    assert last is not None
    assert int(np.count_nonzero(last)) > 20


def test_farneback_moves_right_and_lucas_kanade_tracks():
    rng = np.random.default_rng(0)
    patch = rng.integers(0, 255, size=(30, 30), dtype=np.uint8)
    first = np.zeros((80, 120), dtype=np.uint8)
    second = np.zeros_like(first)
    first[20:50, 20:50] = patch
    second[20:50, 32:62] = patch
    flow = farneback_flow(first, second)
    assert float(np.mean(flow[25:45, 36:52, 0])) > 1.0
    points, _next, status = lucas_kanade(first, second, max_corners=40)
    assert points is not None and status is not None
    assert int(status.sum()) >= 1


def test_small_contours_are_removed():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (5, 5), (10, 12), 255, thickness=-1)
    cv2.rectangle(mask, (30, 30), (80, 80), 255, thickness=-1)
    regions = find_regions(mask, min_area=100)
    assert len(regions) == 1
    assert regions[0].area > 100


def test_direction_and_line_crossing():
    assert estimate_direction([(0, 0), (30, 2)]) == "right"
    assert estimate_direction([(0, 0), (1, 25)]) == "down"
    assert estimate_direction([(0, 0), (1, 1)], min_displacement=5) == "stationary"
    line = ((0.0, 100.0), (200.0, 100.0))
    assert detect_line_crossing((50.0, 90.0), (50.0, 120.0), line) == "down"
    assert detect_line_crossing((150.0, 90.0), (150.0, 120.0), ((0.0, 100.0), (20.0, 100.0))) is None
    vertical = ((100.0, 0.0), (100.0, 200.0))
    assert detect_line_crossing((80.0, 40.0), (130.0, 42.0), vertical) == "right"
    assert segments_intersect((0, 0), (10, 0), (0, 5), (10, 5)) is False


def test_speed_conversion_is_labeled_by_scale():
    px = path_speed_px_per_sec([(0, 0), (10, 0)], [0.0, 0.5])
    assert px == pytest.approx(20.0)
    assert speed_kmh(px, 0.05) == pytest.approx(3.6)
    assert speed_kmh(px, 0.0) is None


def test_counter_does_not_repeat_a_track():
    counter = ObjectCounter()
    for _ in range(5):
        counter.observe_detection("car")
        counter.observe_track(1, "car")
    counter.observe_detection("car")
    counter.observe_track(1, "car")
    for _ in range(5):
        counter.observe_detection("person")
        counter.observe_track(2, "person")
    assert counter.class_counts["car"] == 1
    assert counter.unique_total == 2
    assert counter.total_detections == 11
    assert counter.summary()["vehicles"] == 1
    assert counter.summary()["people"] == 1


def test_heatmap_increases_only_inside_the_frame():
    heat = HeatmapAccumulator(100, 80, scale=0.5)
    before = float(heat.acc.sum())
    heat.add_points([(20, 20), (1000, 1000)])
    assert float(heat.acc.sum()) > before
    assert heat.total == 1
    color = heat.color_image()
    assert color is not None and color.shape == (80, 100, 3)


def test_stream_url_validation():
    assert validate_stream_url("http://192.168.1.5:8080/video").startswith("http")
    assert validate_stream_url("rtsp://user:pass@10.0.0.8:554/live").startswith("rtsp")
    with pytest.raises(CameraError):
        validate_stream_url("ftp://example.com/stream")
    with pytest.raises(CameraError):
        validate_stream_url("not a url")


def test_motion_analyzer_counts_one_crossing_per_direction():
    analyzer = MotionAnalyzer()
    line = ((0.0, 50.0), (100.0, 50.0))
    for index in range(4):
        analyzer.update(3, (20.0, 40.0), index * 0.1, index + 1, "person", line)
    _direction, crossed = analyzer.update(3, (20.0, 70.0), 0.5, 5, "person", line)
    _direction, again = analyzer.update(3, (22.0, 90.0), 0.6, 6, "person", line)
    assert crossed == "down"
    assert again is None
    assert analyzer.crossing_counts["down"] == 1


class MovingCar:
    """Deterministic detector used to exercise tracking without downloading YOLO."""

    def __init__(self) -> None:
        self.n = 0
        self.last_device = "cpu"

    def detect(self, frame, *, conf, iou, class_names, imgsz, prefer_gpu=False):
        _ = (conf, iou, class_names, imgsz, prefer_gpu)
        height, width = frame.shape[:2]
        self.n += 1
        y = min(8 + self.n * 5, height - 30)
        x = int(width * 0.3)
        return [Detection((x, y, x + 36, y + 24), 0.95, 2, "car")]

    def class_name(self, class_id):
        return "car"


def test_pipeline_tracks_one_car_and_counts_one_crossing(tmp_path: Path):
    video = generate_motion_sample(tmp_path / "motion.avi", width=160, height=120, frames=36, fps=12)
    meta = probe_video(video)
    assert meta.width == 160
    assert meta.frame_count == 36
    settings = default_settings()
    settings.update(
        {
            "line_enabled": True,
            "line_x1": 0.0,
            "line_y1": 0.55,
            "line_x2": 1.0,
            "line_y2": 0.55,
            "show_trajectories": True,
            "show_heatmap": False,
            "show_bg": False,
            "show_flow": False,
            "frame_stride": 1,
            "all_classes": True,
        }
    )
    processor = StreamProcessor(video, settings, "file", detector=MovingCar())
    try:
        while processor.status == "running":
            processor.process_chunk(12)
        result = processor.build_result()
    finally:
        processor.close()
    assert result["processed_frames"] == 36
    assert result["unique_counts"].get("car") == 1
    assert result["crossing_counts"].get("down", 0) == 1
    assert result["people"] == 0
    assert result["vehicles"] == 1
    assert result["heatmap_points"] > 0
    assert result["algorithm_fps"] > 0
    assert Path(result["detections_csv"]).is_file()
    assert Path(result["output_video"]).is_file()
    assert Path(result["snapshot"]).is_file()


def test_comparison_reports_positive_measured_fps():
    frames = []
    for index in range(8):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        frame[20:40, 10 + index * 4 : 28 + index * 4] = (255, 255, 255)
        frames.append(frame)

    def detect_fn(frame):
        return [Detection((10, 10, 30, 30), 0.8, 0, "person")]

    measured = compare_methods(frames, detect_fn, min_area=5, warmup=3)
    assert measured["timed_frames"] > 0
    for stats in measured["methods"].values():
        assert stats["fps"] > 0
        assert stats["mean_ms"] > 0
    assert measured["images"]["mog2"].shape[:2] == frames[-1].shape[:2]


def test_csv_and_pdf_use_the_supplied_results(tmp_path: Path):
    if arabic_font_path() is None:
        pytest.skip("Arabic font is not installed")
    snapshot = tmp_path / "snap.jpg"
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    cv2.imwrite(str(snapshot), image)
    result = {
        "processed_frames": 4,
        "total_frames": 4,
        "total_detections": 4,
        "unique_tracks": 1,
        "people": 1,
        "vehicles": 0,
        "cars": 0,
        "motorcycles": 0,
        "buses": 0,
        "trucks": 0,
        "buses_trucks": 0,
        "crossing_total": 1,
        "avg_processing_fps": 10.0,
        "algorithm_fps": 12.0,
        "processing_time_sec": 0.4,
        "compute_time_sec": 0.3,
        "video_fps": 10,
        "video_duration_sec": 0.4,
        "width": 64,
        "height": 48,
        "source_name": "unit",
        "source_type": "file",
        "device": "cpu",
        "started_at": "2026-01-01",
        "finished_at": "2026-01-01",
        "unique_counts": {"person": 1},
        "frequency_counts": {"person": 4},
        "direction_counts": {"down": 1},
        "timeline": [
            {"time_sec": 0.0, "detections": 1, "unique_cumulative": 1},
            {"time_sec": 0.2, "detections": 1, "unique_cumulative": 1},
        ],
        "snapshot": str(snapshot),
        "settings": {"conf": 0.35, "imgsz": 320, "classes": ["person"], "all_classes": False},
    }
    csv_path = write_counts_csv(tmp_path / "counts.csv", result)
    text = csv_path.read_text(encoding="utf-8-sig")
    assert "person" in text
    pdf = generate_pdf_report(result, tmp_path / "report.pdf")
    assert pdf.is_file()
    assert pdf.stat().st_size > 2000
