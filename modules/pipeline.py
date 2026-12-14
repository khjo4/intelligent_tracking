"""Per-frame vision pipeline shared by files, webcams, and IP cameras."""
#معالجة كل إطار بشكل منفصل
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import arabic_name, direction_label
from modules.annotate import annotate_frame
from modules.background_subtraction import BackgroundModels
from modules.contour_detection import draw_regions, find_regions
from modules.heatmap import HeatmapAccumulator
from modules.image_filters import apply_filter
from modules.morphology import apply_morphology
from modules.motion_analysis import MotionAnalyzer, speed_kmh
from modules.object_counter import ObjectCounter
from modules.optical_flow import farneback_visual, lucas_kanade_visual, to_gray
from modules.tracker import ObjectTracker, iter_tracks, scaled_lost_track_buffer


def _as_bgr(frame: np.ndarray) -> np.ndarray:  # تحوّل الإطار إلى BGR ليُستخدم في كل الخطوات
    """Share one BGR frame between detection, drawing, and the saved video."""
    from modules.detector import coerce_bgr_uint8

    return coerce_bgr_uint8(frame)


def _canonical_name(detector, class_id, carried: str | None) -> str:  # تفضّل اسم الصنف من النموذج على الاسم المرفق
    """Prefer ``model.names[class_id]`` over a name carried beside the box.

    The carried string can belong to a different row after tracking, or it can
    be the label of a position in the selected-class list. The model id is the
    one YOLO actually predicted.
    """
    resolved = None
    if class_id is not None and hasattr(detector, "class_name"):
        try:
            resolved = detector.class_name(int(class_id))
        except (TypeError, ValueError):
            resolved = None
    if resolved and str(resolved) != str(int(class_id)):
        return str(resolved)
    if carried:
        return str(carried)
    return str(resolved or "unknown")


@dataclass
class FramePacket:  # نتائج معالجة إطار واحد
    """Outputs of processing one frame."""

    annotated: np.ndarray
    records: list[dict] = field(default_factory=list)
    mask: np.ndarray | None = None
    flow: np.ndarray | None = None
    detection_count: int = 0


class FramePipeline:  # تكشف وتتتبّع وتحلّل إطاراً بعد إطار
    """Detect, track, and analyze one frame at a time.

    The detector is injected so tests can replace YOLO with a deterministic
    detector. Production code passes an ``ObjectDetector``.
    """

    def __init__(  # تجهّز الكاشف والمتتبع والعدّادات حسب الإعدادات
        self,
        settings: dict,
        fps: float,
        width: int,
        height: int,
        source_type: str,
        detector,
    ) -> None:
        self.settings = settings
        self.fps = float(fps) if fps and fps > 1 else 25.0
        self.width = int(width)
        self.height = int(height)
        self.source_type = source_type
        self.detector = detector
        self.device_used = "cpu"
        lost = scaled_lost_track_buffer(
            settings.get("lost_track_buffer", 30),
            settings.get("frame_stride", 1),
        )
        self.tracker = ObjectTracker(frame_rate=self.fps, lost_track_buffer=lost)
        self.counter = ObjectCounter()
        self.motion = MotionAnalyzer()
        self.heatmap = HeatmapAccumulator(self.width, self.height)
        self.bg: BackgroundModels | None = None
        self._bg_signature: tuple | None = None
        self.prev_gray: np.ndarray | None = None
        self._time_origin: float | None = None
        self._prev_wall: float | None = None
        self._media_time = 0.0

    def _background(self) -> BackgroundModels:  # ترجع نماذج الخلفية وتعيد إنشاءها إذا تغيّرت الإعدادات
        signature = (
            int(self.settings.get("bg_history", 400)),
            float(self.settings.get("bg_var_threshold", 16.0)),
            bool(self.settings.get("detect_shadows", True)),
        )
        if self.bg is None or signature != self._bg_signature:
            self.bg = BackgroundModels(*signature)
            self._bg_signature = signature
        return self.bg

    def _timestamp(self, frame_idx: int, wall_time: float | None, collapse_stall: bool) -> float:  # ترجع زمن الإطار بالثواني على ساعة الوسائط
        """Return seconds on the media clock.

        File sources use the frame index. Live sources use the supplied clock,
        but a gap caused by a Streamlit rerun is collapsed to one frame so
        speeds and crossing times are not stretched by UI pauses.
        """
        if self.source_type == "file" or wall_time is None:
            return float(frame_idx) / self.fps
        wall = float(wall_time)
        frame_dt = 1.0 / self.fps if self.fps > 0 else 0.04
        if self._prev_wall is None:
            self._prev_wall = wall
            self._media_time = 0.0
            return 0.0
        delta = wall - self._prev_wall
        self._prev_wall = wall
        stall = collapse_stall and delta > frame_dt
        # A multi-second jump is a paused event loop, not object motion.
        if delta < 0 or stall or delta > max(15.0, frame_dt * 8):
            delta = frame_dt
        self._media_time += delta
        return self._media_time

    def process_frame(  # تعالج إطاراً وترجع الإطار المرسوم والنتائج
        self,
        frame: np.ndarray,
        frame_idx: int,
        wall_time: float | None = None,
        collapse_stall: bool = False,
    ) -> FramePacket:
        """Run the configured techniques and return an annotated frame."""
        settings = self.settings
        timestamp = self._timestamp(frame_idx, wall_time, collapse_stall)
        if self._time_origin is None:
            self._time_origin = timestamp
        relative_time = timestamp - self._time_origin

        frame = _as_bgr(frame)
        working = frame
        display = frame
        filter_name = settings.get("filter_name", "none")
        if filter_name and filter_name != "none":
            filtered = apply_filter(frame, filter_name, settings)
            if settings.get("filter_before_detect", False):
                working = filtered
            if settings.get("preview_filter", False) or settings.get("filter_before_detect", False):
                display = filtered

        class_names = None if settings.get("all_classes") else list(settings.get("classes") or [])
        allowed_names = None if class_names is None else {str(name).strip().casefold() for name in class_names}
        detections = self.detector.detect(
            working,
            conf=float(settings.get("conf", 0.35)),
            iou=float(settings.get("iou", 0.45)),
            class_names=class_names,
            imgsz=int(settings.get("imgsz", 640)),
            prefer_gpu=bool(settings.get("prefer_gpu", False)),
        )
        self.device_used = getattr(self.detector, "last_device", "cpu")
        tracked = self.tracker.update(detections)
        rows = iter_tracks(tracked)

        mask = None
        if settings.get("show_bg") or settings.get("show_contours"):
            mask = self._background().apply(
                working,
                str(settings.get("bg_method", "MOG2")),
                threshold=int(settings.get("mask_threshold", 200)),
            )
            morph = settings.get("morph_op", "none")
            if morph and morph != "none":
                mask = apply_morphology(mask, morph, int(settings.get("morph_ksize", 5)))

        annotated = display.copy()
        if settings.get("show_contours") and mask is not None:
            regions = find_regions(mask, float(settings.get("min_contour_area", 500)))
            annotated = draw_regions(annotated, regions)

        flow_image = None
        if settings.get("show_flow"):
            gray = to_gray(working)
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                if settings.get("flow_method") == "lucas_kanade":
                    flow_image, _vectors = lucas_kanade_visual(annotated, self.prev_gray, gray)
                    annotated = flow_image
                else:
                    flow_image, _raw = farneback_visual(self.prev_gray, gray)
            self.prev_gray = gray
        else:
            self.prev_gray = None

        height, width = annotated.shape[:2]
        line = None
        if settings.get("line_enabled", False):
            line = (
                (float(settings.get("line_x1", 0.1)) * width, float(settings.get("line_y1", 0.5)) * height),
                (float(settings.get("line_x2", 0.9)) * width, float(settings.get("line_y2", 0.5)) * height),
            )

        meters_per_pixel = float(settings.get("meters_per_pixel") or 0.0)
        show_speed = bool(settings.get("speed_enabled", False))
        records: list[dict] = []
        centers: list[tuple[float, float]] = []
        display_rows: list[tuple] = []
        crossings = 0
        for xyxy, track_id, class_id, confidence, class_name in rows:
            name = _canonical_name(self.detector, class_id, class_name)
            if allowed_names is not None and name.strip().casefold() not in allowed_names:
                continue
            drawn_name = name
            x1, y1, x2, y2 = [float(value) for value in xyxy]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            self.counter.observe_detection(name)
            direction = "unknown"
            px_speed = 0.0
            kmh = None
            if track_id is not None:
                self.counter.observe_track(track_id, name, frame_idx)
                drawn_name = self.counter.majority_class(track_id) or name
                centers.append((cx, cy))
                direction, crossed = self.motion.update(
                    track_id,
                    (cx, cy),
                    timestamp,
                    frame_idx,
                    drawn_name,
                    line,
                )
                if crossed:
                    crossings += 1
                px_speed = self.motion.speed_px(track_id)
                if show_speed:
                    kmh = speed_kmh(px_speed, meters_per_pixel)
            records.append(
                {
                    "frame": int(frame_idx),
                    "time_sec": round(relative_time, 4),
                    "track_id": "" if track_id is None else int(track_id),
                    "class_name": name,
                    "class_name_ar": arabic_name(name),
                    "confidence": None if confidence is None else round(float(confidence), 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "direction": direction,
                    "direction_ar": direction_label(direction),
                    "speed_px_s": round(px_speed, 3),
                    "speed_kmh_est": "" if kmh is None else round(kmh, 3),
                }
            )
            display_rows.append((xyxy, track_id, class_id, confidence, drawn_name))

        if centers:
            self.heatmap.add_points(centers)
        self.counter.add_timeline(frame_idx, timestamp, len(rows))

        if settings.get("show_heatmap"):
            annotated = self.heatmap.overlay(annotated, alpha=0.4)

        annotated = annotate_frame(
            annotated,
            display_rows,
            self.motion,
            line=line,
            show_trajectories=bool(settings.get("show_trajectories", True)),
            show_ids=bool(settings.get("show_ids", True)),
            show_conf=bool(settings.get("show_conf", True)),
            show_speed=show_speed,
            meters_per_pixel=meters_per_pixel,
            detections_in_frame=len(rows),
            unique_tracks=self.counter.unique_total,
            crossings_in_frame=crossings,
        )
        return FramePacket(
            annotated=annotated,
            records=records,
            mask=mask,
            flow=flow_image,
            detection_count=len(rows),
        )

    def snapshot(self, *, include_history: bool = True) -> dict:  # ترجع نسخة من الإحصاءات الحالية
        """Copy the current aggregates. These values come only from processed frames.

        ``include_history=False`` skips the timeline, per-track rows, and
        crossing event list so a live refresh does not copy the whole run.
        """
        totals = self.counter.summary()
        meters = float(self.settings.get("meters_per_pixel") or 0.0)
        if include_history:
            direction_counts = self.motion.direction_counts()
            crossing_events = list(self.motion.crossing_events)
            timeline = list(self.counter.timeline)
            tracks = self.motion.track_rows(meters)
        else:
            direction_counts = {}
            crossing_events = []
            timeline = []
            tracks = []
        return {
            "total_detections": self.counter.total_detections,
            "unique_tracks": self.counter.unique_total,
            "unique_counts": dict(self.counter.class_counts),
            "frequency_counts": dict(self.counter.frequency),
            "direction_counts": direction_counts,
            "crossing_counts": dict(self.motion.crossing_counts),
            "crossing_total": int(sum(self.motion.crossing_counts.values())),
            "crossing_events": crossing_events,
            "timeline": timeline,
            "tracks": tracks,
            "people": totals["people"],
            "vehicles": totals["vehicles"],
            "cars": totals["cars"],
            "motorcycles": totals["motorcycles"],
            "buses": totals["buses"],
            "trucks": totals["trucks"],
            "buses_trucks": totals["buses_trucks"],
            "bicycles": totals["bicycles"],
            "dogs": totals["dogs"],
            "cats": totals["cats"],
            "device": self.device_used,
            "heatmap_points": self.heatmap.total,
        }
