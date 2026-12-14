"""ByteTrack multi-object tracking.

Current Supervision releases delegate ByteTrack to the separate ``trackers``
package. The wrapper keeps that dependency in one place and treats an
unmatched id of -1 as "no identity yet".
"""
#متتبع الأجسام
from __future__ import annotations

import inspect

import numpy as np

from config import MIN_CONSECUTIVE_FRAMES
from modules.datatypes import Detection
from modules.errors import AppError


def scaled_lost_track_buffer(lost_track_buffer: int, frame_stride: int) -> int:  # تضرب مهلة فقدان المسار بخطوة الإطارات المتخطّاة
    """Keep a lost id alive for the same amount of source time when frames are skipped."""
    return max(1, int(lost_track_buffer) * max(1, int(frame_stride)))


def tracker_options(  # تجهّز خيارات ByteTrack
    *,
    frame_rate: float = 30.0,
    lost_track_buffer: int = 30,
    activation_threshold: float = 0.25,
    match_threshold: float = 0.2,
) -> dict:
    """Keyword arguments ByteTrack accepts. Short tracks stay internal."""
    activation = float(activation_threshold)
    return {
        "lost_track_buffer": int(max(1, lost_track_buffer)),
        "frame_rate": float(max(1.0, frame_rate)),
        "track_activation_threshold": activation,
        # لا يُعطى رقم المسار إلا بعد عدة إطارات متتالية
        "minimum_consecutive_frames": int(MIN_CONSECUTIVE_FRAMES),
        "minimum_iou_threshold": float(match_threshold),
        "high_conf_det_threshold": activation,
    }


def _import_tracker():  # تستورد مكتبتي supervision وByteTrack
    try:
        import supervision as sv
        from trackers import ByteTrackTracker
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise AppError(
            "مكتبة trackers غير مثبتة، وهي التي توفر خوارزمية ByteTrack. ثبّت المتطلبات أولاً."
        ) from exc
    return sv, ByteTrackTracker


class ObjectTracker:  # تحافظ على أرقام المسارات بين الإطارات بـ ByteTrack
    """Maintain track identities across frames with ByteTrack.

    ByteTrack associates high-confidence and low-confidence detections with a
    motion model. A track that disappears can be recovered while it remains
    inside ``lost_track_buffer`` frames. A longer absence may receive a new
    identity; that is a limitation of the tracker.
    """

    def __init__(  # تنشئ متتبع ByteTrack بالإعدادات المناسبة
        self,
        frame_rate: float = 30.0,
        lost_track_buffer: int = 30,
        activation_threshold: float = 0.25,
        match_threshold: float = 0.2,
    ) -> None:
        sv, tracker_cls = _import_tracker()
        signature = inspect.signature(tracker_cls.__init__).parameters
        candidates = tracker_options(
            frame_rate=frame_rate,
            lost_track_buffer=lost_track_buffer,
            activation_threshold=activation_threshold,
            match_threshold=match_threshold,
        )
        kwargs = {key: value for key, value in candidates.items() if key in signature}
        self._sv = sv
        self.tracker = tracker_cls(**kwargs)

    def update(self, detections: list[Detection]):  # تمرّر الكشوفات للمتتبع وترجع المسارات بأرقامها
        """Return supervision detections that include ``tracker_id``."""
        sv = self._sv
        if not detections:
            empty = sv.Detections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                confidence=np.empty((0,), dtype=np.float32),
                class_id=np.empty((0,), dtype=np.int32),
            )
            return self.tracker.update(empty)
        xyxy = np.array([item.xyxy for item in detections], dtype=np.float32)
        confidence = np.array([item.confidence for item in detections], dtype=np.float32)
        class_id = np.array([item.class_id for item in detections], dtype=np.int32)
        names = np.array([item.class_name for item in detections], dtype=object)
        tracked_input = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            data={"class_name": names},
        )
        return self.tracker.update(tracked_input)


def iter_tracks(tracked) -> list[tuple[np.ndarray, int | None, int | None, float | None, str | None]]:  # تحوّل نتيجة المتتبع إلى صفوف بسيطة
    """Normalize a supervision detection object into plain tuples."""
    count = len(tracked)
    if count == 0:
        return []
    tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else [None] * count
    class_ids = tracked.class_id if tracked.class_id is not None else [None] * count
    confidences = tracked.confidence if tracked.confidence is not None else [None] * count
    stored_names = None
    data = getattr(tracked, "data", None) or {}
    if "class_name" in data:
        stored_names = data["class_name"]
    rows = []
    for index in range(count):
        raw_id = tracker_ids[index]
        track_id = None if raw_id is None or int(raw_id) < 0 else int(raw_id)
        class_id = class_ids[index]
        confidence = confidences[index]
        name = None
        if stored_names is not None and index < len(stored_names):
            name = None if stored_names[index] is None else str(stored_names[index])
        rows.append(
            (
                tracked.xyxy[index],
                track_id,
                None if class_id is None else int(class_id),
                None if confidence is None else float(confidence),
                name,
            )
        )
    return rows
