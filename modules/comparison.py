"""Timed comparison of background subtraction, contours, and YOLO."""
#مقارنة الطرق الكلاسيكية مع الكاشف
from __future__ import annotations

import time

import numpy as np

from modules.annotate import draw_boxes_only
from modules.background_subtraction import create_subtractor, foreground_mask
from modules.contour_detection import draw_regions, find_regions
from modules.morphology import apply_morphology


def _time_call(function, frames: list[np.ndarray]) -> tuple[float, float, int]:  # تقيس متوسط زمن المعالجة وعدد الإطارات بالثانية
    """Return mean milliseconds, frames per second, and the number of timed frames."""
    if not frames:
        return 0.0, 0.0, 0
    started = time.perf_counter()
    for frame in frames:
        function(frame)
    elapsed = time.perf_counter() - started
    count = len(frames)
    mean_ms = (elapsed / count) * 1000.0
    fps = count / elapsed if elapsed > 0 else 0.0
    return mean_ms, fps, count


def compare_methods(  # تقارن الطرق الكلاسيكية مع الكاشف على نفس الإطارات
    frames: list[np.ndarray],
    detect_fn,
    *,
    min_area: float = 500.0,
    warmup: int = 5,
) -> dict:
    """Measure classical methods and a detector function on the same frames.

    The first frames warm up the background models and are excluded from the
    timing when more than one frame is available. No speed value is invented:
    every FPS figure is ``timed_frames / measured_seconds``.
    """
    if not frames:
        raise ValueError("لا توجد إطارات للمقارنة")
    warmup_count = min(max(0, int(warmup)), max(0, len(frames) - 1))
    warm_frames = frames[:warmup_count]
    timed_frames = frames[warmup_count:]
    history = max(20, len(frames))

    mog2 = create_subtractor("MOG2", history=history, var_threshold=16, detect_shadows=True)
    knn = create_subtractor("KNN", history=history, detect_shadows=True)
    for frame in warm_frames:
        foreground_mask(mog2, frame)
        foreground_mask(knn, frame)

    mog2_ms, mog2_fps, timed = _time_call(lambda frame: foreground_mask(mog2, frame), timed_frames)
    # Rebuild KNN so its timed pass is independent from the extra MOG2 updates.
    knn = create_subtractor("KNN", history=history, detect_shadows=True)
    for frame in warm_frames:
        foreground_mask(knn, frame)
    knn_ms, knn_fps, _timed = _time_call(lambda frame: foreground_mask(knn, frame), timed_frames)

    contour_model = create_subtractor("MOG2", history=history, var_threshold=16, detect_shadows=True)

    def contour_pipeline(frame: np.ndarray) -> np.ndarray:  # طريقة الكشف الكلاسيكية: طرح الخلفية ثم فتح القناع ثم المناطق
        mask = foreground_mask(contour_model, frame)
        mask = apply_morphology(mask, "open", 3)
        find_regions(mask, min_area)
        return mask

    for frame in warm_frames:
        contour_pipeline(frame)
    contour_ms, contour_fps, _timed = _time_call(contour_pipeline, timed_frames)

    def detector_only(frame: np.ndarray):  # طريقة الكاشف الذكي
        return detect_fn(frame)

    yolo_ms, yolo_fps, _timed = _time_call(detector_only, timed_frames)

    last = frames[-1]
    mog2_preview = foreground_mask(mog2, last)
    knn_preview = foreground_mask(knn, last)
    contour_mask = apply_morphology(foreground_mask(contour_model, last), "open", 3)
    regions = find_regions(contour_mask, min_area)
    contour_preview = draw_regions(last, regions)
    try:
        detections = list(detect_fn(last) or [])
        yolo_error = None
    except Exception as exc:
        detections = []
        yolo_error = str(exc)
    yolo_preview = draw_boxes_only(last, detections)

    foreground_mog2 = int(np.count_nonzero(mog2_preview))
    foreground_knn = int(np.count_nonzero(knn_preview))
    return {
        "frame_count": len(frames),
        "warmup_frames": warmup_count,
        "timed_frames": timed,
        "width": int(last.shape[1]),
        "height": int(last.shape[0]),
        "methods": {
            "MOG2": {"mean_ms": mog2_ms, "fps": mog2_fps, "timed_frames": timed},
            "KNN": {"mean_ms": knn_ms, "fps": knn_fps, "timed_frames": timed},
            "Contours": {"mean_ms": contour_ms, "fps": contour_fps, "timed_frames": timed},
            "YOLO": {"mean_ms": yolo_ms, "fps": yolo_fps, "timed_frames": timed},
        },
        "foreground_pixels": {"MOG2": foreground_mog2, "KNN": foreground_knn},
        "contour_count": len(regions),
        "yolo_count": len(detections),
        "yolo_error": yolo_error,
        "images": {
            "original": last,
            "mog2": mog2_preview,
            "knn": knn_preview,
            "contours": contour_preview,
            "yolo": yolo_preview,
        },
    }
