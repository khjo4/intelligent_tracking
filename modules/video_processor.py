"""Video, webcam, and IP-camera processing with explicit resource cleanup."""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    CSV_DIR,
    DETECTION_CSV_FIELDS,
    FRAMES_DIR,
    HEATMAPS_DIR,
    VIDEOS_DIR,
    ensure_dirs,
)
from modules.errors import CameraError, VideoOpenError
from modules.pipeline import FramePipeline

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Measured properties of a video file. Unknown values stay at zero."""

    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float
    fourcc: str


def validate_stream_url(url: str) -> str:
    """Accept HTTP(S) and RTSP URLs and reject every other scheme."""
    value = (url or "").strip()
    if not value or any(character in value for character in "\r\n\t "):
        raise CameraError("عنوان البث فارغ أو يحتوي على مسافات غير مسموحة")
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme.lower() not in {"http", "https", "rtsp", "rtsps"}:
        raise CameraError("بروتوكول البث يجب أن يكون HTTP أو HTTPS أو RTSP")
    if not parsed.netloc:
        raise CameraError("عنوان البث لا يحتوي على عنوان الجهاز أو المنفذ")
    return value


def is_allowed_video_name(name: str) -> bool:
    return Path(name).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def save_upload(data: bytes, original_name: str, directory: Path) -> Path:
    """Store an uploaded video under a sanitized file name."""
    if not data:
        raise VideoOpenError("الملف المرفوع فارغ")
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoOpenError("صيغة غير مدعومة. الصيغ المسموحة هي MP4 و AVI و MOV")
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(original_name).stem
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in stem)[:40]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = directory / f"{stamp}_{safe or 'video'}{suffix}"
    destination.write_bytes(data)
    return destination


def _fourcc_text(capture: cv2.VideoCapture) -> str:
    value = int(capture.get(cv2.CAP_PROP_FOURCC))
    characters = [chr((value >> (8 * index)) & 0xFF) for index in range(4)]
    text = "".join(characters).strip()
    return text or "—"


def probe_video(path: str | Path) -> VideoMetadata:
    """Open a file, read its properties, and confirm that one frame decodes."""
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoOpenError("ملف الفيديو غير موجود")
    if file_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoOpenError("صيغة غير مدعومة. الصيغ المسموحة هي MP4 و AVI و MOV")
    capture = cv2.VideoCapture(str(file_path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو. قد يكون الملف تالفاً أو الترميز غير مدعوم")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoOpenError("تعذر قراءة أي إطار من الفيديو")
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        if frame_count < 0:
            frame_count = 0
        duration = frame_count / fps if fps > 1 and frame_count > 0 else 0.0
        return VideoMetadata(
            path=str(file_path),
            fps=fps if fps > 1 else 0.0,
            frame_count=max(0, frame_count),
            width=int(width),
            height=int(height),
            duration_sec=float(duration),
            fourcc=_fourcc_text(capture),
        )
    finally:
        capture.release()


def read_frames(path: str | Path, count: int, stride: int = 1) -> list[np.ndarray]:
    """Read up to ``count`` frames, keeping one frame every ``stride`` frames."""
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو لقراءة العينة")
        index = 0
        step = max(1, int(stride))
        while len(frames) < int(count):
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(frame)
            index += 1
    finally:
        capture.release()
    if not frames:
        raise VideoOpenError("لم يتم قراءة أي إطار من الفيديو")
    return frames


def read_frame_at(path: str | Path, index: int) -> np.ndarray:
    """Read one frame. Seeking is attempted first, then a sequential fallback."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو")
        target = max(0, int(index))
        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        current = None
        for _ in range(target + 1):
            ok, current = capture.read()
            if not ok:
                break
        if current is None:
            raise VideoOpenError("تعذر قراءة الإطار المطلوب")
        return current
    finally:
        capture.release()


def read_two_frames(path: str | Path, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a frame and the frame that follows it."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو")
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
        ok1, first = capture.read()
        ok2, second = capture.read()
        if not ok1 or not ok2 or first is None or second is None:
            raise VideoOpenError("يلزم إطاران متتاليان. اختر إطاراً أبكر داخل الفيديو")
        return first, second
    finally:
        capture.release()


def open_webcam(index: int) -> cv2.VideoCapture:
    """Open a local camera. On Windows, DirectShow avoids a long default timeout."""
    camera_index = int(index)
    if camera_index < 0 or camera_index > 10:
        raise CameraError("رقم الكاميرا يجب أن يكون بين 0 و 10")
    if sys.platform.startswith("win"):
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise CameraError("تعذر فتح الكاميرا. تأكد من توصيلها ومن أنها غير مستخدمة في تطبيق آخر")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def open_ip_camera(url: str) -> cv2.VideoCapture:
    """Open an HTTP or RTSP stream. The phone must expose a camera URL."""
    stream = validate_stream_url(url)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;7000000|max_delay;500000"
    capture = cv2.VideoCapture(stream, cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            "تعذر الاتصال بالبث. تحقق من العنوان، ومن أن الهاتف والحاسوب على الشبكة نفسها، "
            "ومن أن تطبيق بث الكاميرا يعمل"
        )
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def test_source(source, source_type: str) -> tuple[bool, str, np.ndarray | None]:
    """Try to read one frame. The capture is always released."""
    try:
        if source_type == "webcam":
            capture = open_webcam(int(source))
        elif source_type == "ip":
            capture = open_ip_camera(str(source))
        else:
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                capture.release()
                raise VideoOpenError("تعذر فتح ملف الفيديو")
    except (CameraError, VideoOpenError) as exc:
        return False, str(exc), None
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            return False, "تم فتح المصدر لكن لم تصل أي صورة", None
        return True, "تم الاتصال وقراءة إطار بنجاح", frame
    finally:
        capture.release()


def scan_webcams(max_index: int = 4) -> list[int]:
    """Return camera indexes that produce a frame. Missing cameras are skipped."""
    available = []
    for index in range(max(0, int(max_index)) + 1):
        ok, _message, frame = test_source(index, "webcam")
        if ok and frame is not None:
            available.append(index)
    return available


def open_writer(path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    """Open a video writer, trying several codecs and falling back to AVI."""
    rate = float(fps) if fps and 1 < fps < 240 else 25.0
    size = (int(width), int(height))
    candidates = [
        ("avc1", path.with_suffix(".mp4")),
        ("H264", path.with_suffix(".mp4")),
        ("mp4v", path.with_suffix(".mp4")),
        ("MJPG", path.with_suffix(".avi")),
        ("XVID", path.with_suffix(".avi")),
    ]
    for codec, destination in candidates:
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*codec), rate, size)
        if writer.isOpened():
            return writer, destination
        writer.release()
        if destination.exists() and destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
    raise VideoOpenError("تعذر إنشاء ملف الفيديو الناتج على هذا الجهاز")


class StreamProcessor:
    """Process a file or a live stream in small chunks and release every resource."""

    def __init__(self, source, settings: dict, source_type: str, detector=None) -> None:
        ensure_dirs()
        self.source = source
        self.settings = settings
        self.source_type = source_type
        self._detector = detector
        self.meta: VideoMetadata | None = None
        self.cap: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self.csv_file = None
        self.csv_writer = None
        self.pipeline: FramePipeline | None = None
        self.frame_idx = 0
        self.processed = 0
        self.status = "running"
        self.error = None
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.active_time = 0.0
        self.compute_time = 0.0
        self.last_annotated = None
        self.last_original = None
        self.last_mask = None
        self.last_flow = None
        self.output_video: Path | None = None
        self.detections_csv: Path | None = None
        self.counts_csv: Path | None = None
        self.snapshot_path: Path | None = None
        self.heatmap_path: Path | None = None
        self.stride = max(1, int(settings.get("frame_stride", 1)))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._stamp = stamp
        self.source_name = self._source_label()
        self._open_capture()
        self.detections_csv = CSV_DIR / f"detections_{stamp}.csv"
        self.csv_file = open(self.detections_csv, "w", newline="", encoding="utf-8-sig")
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=DETECTION_CSV_FIELDS, extrasaction="ignore")
        self.csv_writer.writeheader()

    def _source_label(self) -> str:
        if self.source_type == "webcam":
            return f"webcam:{self.source}"
        return str(self.source)

    def _open_capture(self) -> None:
        if self.source_type == "file":
            self.meta = probe_video(self.source)
            self.cap = cv2.VideoCapture(str(self.source))
            if self.cap is None or not self.cap.isOpened():
                raise VideoOpenError("تعذر إعادة فتح الفيديو للمعالجة")
        elif self.source_type == "webcam":
            self.cap = open_webcam(int(self.source))
        elif self.source_type == "ip":
            self.cap = open_ip_camera(str(self.source))
        else:
            raise VideoOpenError("نوع المصدر غير معروف")

    def pause(self) -> None:
        if self.status == "running":
            self.status = "paused"

    def resume(self) -> None:
        if self.status == "paused":
            self.status = "running"

    def _ensure_pipeline(self, frame: np.ndarray) -> None:
        if self.pipeline is not None:
            return
        height, width = frame.shape[:2]
        fps = 0.0
        if self.cap is not None:
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.meta and self.meta.fps > 1:
            fps = self.meta.fps
        if not fps or fps <= 1 or fps > 240:
            fps = 25.0
        if self._detector is None:
            from modules.detector import get_detector

            self._detector = get_detector(str(self.settings.get("model_path", "yolo11n.pt")))
        self.pipeline = FramePipeline(
            settings=self.settings,
            fps=fps,
            width=width,
            height=height,
            source_type=self.source_type,
            detector=self._detector,
        )
        output_fps = fps / float(self.stride)
        self.writer, self.output_video = open_writer(
            VIDEOS_DIR / f"processed_{self._stamp}.mp4",
            output_fps,
            width,
            height,
        )

    def process_chunk(self, frames_to_read: int = 3) -> bool:
        """Process a small batch. Returns True when the stream has ended."""
        if self.cap is None or self.status != "running":
            return self.status == "finished"
        chunk_started = time.perf_counter()
        target = max(1, int(frames_to_read)) * self.stride
        reads = 0
        reached_end = False
        try:
            while reads < target and self.status == "running":
                ok, frame = self.cap.read()
                reads += 1
                if not ok or frame is None:
                    reached_end = True
                    break
                self.frame_idx += 1
                if (self.frame_idx - 1) % self.stride != 0:
                    continue
                self._ensure_pipeline(frame)
                started = time.perf_counter()
                packet = self.pipeline.process_frame(
                    frame,
                    self.frame_idx,
                    wall_time=time.perf_counter(),
                )
                self.compute_time += time.perf_counter() - started
                self.processed += 1
                annotated = packet.annotated
                if annotated.shape[1] != frame.shape[1] or annotated.shape[0] != frame.shape[0]:
                    annotated = cv2.resize(annotated, (frame.shape[1], frame.shape[0]))
                if self.writer is not None:
                    self.writer.write(annotated)
                if self.csv_writer is not None:
                    for record in packet.records:
                        self.csv_writer.writerow(record)
                self.last_annotated = annotated
                self.last_original = frame
                self.last_mask = packet.mask
                self.last_flow = packet.flow
        except Exception:
            self.status = "error"
            raise
        finally:
            if self.csv_file is not None:
                self.csv_file.flush()
            self.active_time += time.perf_counter() - chunk_started
            if reached_end and self.status == "running":
                self.status = "finished"
        return self.status == "finished"

    def live_stats(self) -> dict:
        """Statistics measured so far. Counts stay at zero until objects are seen."""
        data = self.pipeline.snapshot() if self.pipeline is not None else _empty_stats()
        active = self.active_time
        data.update(
            {
                "has_analysis": self.processed > 0,
                "source_name": self.source_name,
                "source_type": self.source_type,
                "width": self.pipeline.width if self.pipeline else (self.meta.width if self.meta else 0),
                "height": self.pipeline.height if self.pipeline else (self.meta.height if self.meta else 0),
                "video_fps": self.pipeline.fps if self.pipeline else (self.meta.fps if self.meta else 0.0),
                "total_frames": self.meta.frame_count if self.meta else 0,
                "video_duration_sec": self.meta.duration_sec if self.meta else 0.0,
                "processed_frames": self.processed,
                "frame_idx": self.frame_idx,
                "processing_time_sec": active,
                "compute_time_sec": self.compute_time,
                "avg_processing_fps": (self.processed / active) if active > 0 else 0.0,
                "algorithm_fps": (self.processed / self.compute_time) if self.compute_time > 0 else 0.0,
                "started_at": self.started_at,
                "output_video": None if self.output_video is None else str(self.output_video),
                "detections_csv": None if self.detections_csv is None else str(self.detections_csv),
                "snapshot": None if self.snapshot_path is None else str(self.snapshot_path),
                "heatmap_png": None if self.heatmap_path is None else str(self.heatmap_path),
                "status": self.status,
                "settings": dict(self.settings),
            }
        )
        return data

    def build_result(self) -> dict:
        """Finalize files and return a plain result dictionary."""
        import copy

        if self.status == "running":
            self.status = "finished"
        self._release_writer()
        self._release_csv()
        result = self.live_stats()
        result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result["settings"] = copy.deepcopy(dict(self.settings))
        result["error"] = self.error
        if self.last_annotated is not None:
            self.snapshot_path = FRAMES_DIR / f"snapshot_{self._stamp}.jpg"
            cv2.imwrite(str(self.snapshot_path), self.last_annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            result["snapshot"] = str(self.snapshot_path)
        if self.pipeline is not None and self.pipeline.heatmap.total > 0:
            base = self.last_original if self.last_original is not None else self.last_annotated
            if base is not None:
                heat = self.pipeline.heatmap.overlay(base, alpha=0.55)
                self.heatmap_path = HEATMAPS_DIR / f"heatmap_{self._stamp}.jpg"
                cv2.imwrite(str(self.heatmap_path), heat, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                result["heatmap_png"] = str(self.heatmap_path)
            result["heatmap"] = self.pipeline.heatmap.acc.copy()
        from modules.report_generator import write_counts_csv

        self.counts_csv = CSV_DIR / f"counts_{self._stamp}.csv"
        write_counts_csv(self.counts_csv, result)
        result["counts_csv"] = str(self.counts_csv)
        return result

    def _release_writer(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def _release_csv(self) -> None:
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def close(self) -> None:
        """Release the capture, writer, and CSV handle. Safe to call twice."""
        self._release_writer()
        self._release_csv()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            logger.debug("processor cleanup failed", exc_info=True)


def _empty_stats() -> dict:
    return {
        "total_detections": 0,
        "unique_tracks": 0,
        "unique_counts": {},
        "frequency_counts": {},
        "direction_counts": {},
        "crossing_counts": {},
        "crossing_total": 0,
        "crossing_events": [],
        "timeline": [],
        "tracks": [],
        "people": 0,
        "vehicles": 0,
        "cars": 0,
        "motorcycles": 0,
        "buses": 0,
        "trucks": 0,
        "buses_trucks": 0,
        "bicycles": 0,
        "dogs": 0,
        "cats": 0,
        "device": "cpu",
        "heatmap_points": 0,
    }
