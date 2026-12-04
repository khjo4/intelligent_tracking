"""Class ids stay tied to model.names, and a live camera does not rerun the page."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from modules.datatypes import Detection
from modules.detector import ObjectDetector, class_name_from_model, coerce_bgr_uint8
from modules.pipeline import FramePipeline, _canonical_name


class _Boxes:
    def __init__(self, rows: list[list[float]]) -> None:
        data = np.asarray(rows, dtype=np.float32)
        self.xyxy = data[:, :4]
        self.conf = data[:, 4]
        self.cls = data[:, 5]

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _Result:
    def __init__(self, rows: list[list[float]]) -> None:
        self.boxes = _Boxes(rows)


class _Model:
    names = {0: "person", 1: "bicycle", 2: "car", 5: "bus", 26: "handbag"}

    def __init__(self) -> None:
        self.kwargs: dict = {}

    def predict(self, frame, **kwargs):
        _ = frame
        self.kwargs = kwargs
        return [
            _Result(
                [
                    [0, 0, 8, 8, 0.91, 2],
                    [1, 1, 9, 9, 0.80, 0],
                    [2, 2, 7, 7, 0.70, 26],
                ]
            )
        ]


def _detector(model: _Model) -> ObjectDetector:
    detector = ObjectDetector.__new__(ObjectDetector)
    detector._model = model
    detector._lock = threading.Lock()
    detector.last_device = "cpu"
    detector._load_unlocked = lambda: model
    return detector


def test_class_filter_uses_model_ids_and_drops_foreign_ids():
    model = _Model()
    found = _detector(model).detect(
        np.zeros((16, 16, 3), dtype=np.uint8),
        conf=0.35,
        iou=0.45,
        class_names=["car", "bus"],
        imgsz=320,
    )
    assert model.kwargs["classes"] == [2, 5]
    assert [(item.class_id, item.class_name) for item in found] == [(2, "car")]


def test_model_name_lookup_is_not_a_filtered_list_index():
    names = {0: "person", 1: "bicycle", 2: "car"}
    assert class_name_from_model(names, 2) == "car"
    assert class_name_from_model(["person", "bicycle", "car"], 2) == "car"
    assert _canonical_name(type("D", (), {"class_name": lambda self, i: names[int(i)]})(), 2, "airplane") == "car"


def test_frame_is_bgr_uint8_before_the_model():
    bgr = np.zeros((4, 5, 3), dtype=np.uint8)
    bgr[0, 0] = (10, 20, 30)
    same = coerce_bgr_uint8(bgr)
    assert same.dtype == np.uint8
    assert same[0, 0].tolist() == [10, 20, 30]
    bgra = np.zeros((4, 5, 4), dtype=np.uint8)
    bgra[0, 0] = (10, 20, 30, 255)
    assert coerce_bgr_uint8(bgra).shape == (4, 5, 3)
    assert coerce_bgr_uint8(bgra)[0, 0].tolist() == [10, 20, 30]
    assert coerce_bgr_uint8(np.full((3, 3), 40, dtype=np.uint8)).shape[-1] == 3
    scaled = coerce_bgr_uint8(np.full((2, 2, 3), 0.5, dtype=np.float32))
    assert scaled.dtype == np.uint8
    assert int(scaled[0, 0, 0]) == 127


def test_pipeline_drops_unselected_classes_and_ignores_a_mismatched_name():
    class Detector:
        last_device = "cpu"

        def class_name(self, class_id: int) -> str:
            return {0: "person", 4: "airplane"}.get(int(class_id), str(class_id))

        def detect(self, frame, **kwargs):
            _ = (frame, kwargs)
            return [
                Detection((2, 2, 12, 20), 0.95, 0, "airplane"),
                Detection((30, 30, 50, 50), 0.95, 4, "person"),
            ]

    pipeline = FramePipeline(
        {"all_classes": False, "classes": ["person"], "conf": 0.35, "iou": 0.45, "imgsz": 320,
         "line_enabled": False, "show_trajectories": False, "show_ids": False, "show_conf": False,
         "show_bg": False, "show_flow": False, "show_contours": False, "filter_name": "none"},
        fps=10,
        width=64,
        height=48,
        source_type="file",
        detector=Detector(),
    )
    packet = pipeline.process_frame(np.zeros((48, 64, 3), dtype=np.uint8), 1)
    assert [row["class_name"] for row in packet.records] == ["person"]


class _LiveCamera:
    status = "running"
    source_type = "webcam"
    processed = 0
    frame_idx = 0
    last_annotated = np.zeros((8, 8, 3), dtype=np.uint8)
    last_mask = None
    last_flow = None
    settings = {"chunk_size": 8}
    calls: list[int]

    def __init__(self) -> None:
        self.calls = []

    def process_chunk(self, steps: int) -> bool:
        self.calls.append(int(steps))
        self.processed += 1
        self.frame_idx = self.processed
        self.last_annotated = np.zeros((8, 8, 3), dtype=np.uint8)
        return False

    def live_stats(self, include_history: bool = False) -> dict:
        _ = include_history
        return {
            "total_frames": 0,
            "processed_frames": self.processed,
            "has_analysis": True,
            "total_detections": 0,
            "unique_tracks": 0,
            "people": 0,
            "vehicles": 0,
            "cars": 0,
            "motorcycles": 0,
            "buses_trucks": 0,
            "crossing_total": 0,
            "avg_processing_fps": 1.0,
            "processing_time_sec": 0.1,
        }


def test_running_camera_paints_one_frame_without_rerunning_the_page(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    job = _LiveCamera()

    def _render():
        from ui.runner import render_runner
        from ui.state import init_state

        init_state()
        render_runner("webcam", 0, ready=True, key_prefix="cam")

    monkeypatch.setattr("ui.runner.get_job", lambda: job)
    app = AppTest.from_function(_render, default_timeout=20)
    app.run()
    assert not app.exception, app.exception
    assert job.calls == [1]
    assert any("الإطار المعالج" in caption for image in app.image for caption in image.captions)
