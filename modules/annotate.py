"""Draw detections, trajectories, the counting line, and an Arabic HUD."""

from __future__ import annotations

import cv2
import numpy as np

from modules.motion_analysis import MotionAnalyzer
from modules.text_render import draw_hud

PALETTE = (
    (235, 140, 37),
    (60, 76, 230),
    (74, 180, 70),
    (40, 170, 230),
    (200, 80, 190),
    (180, 150, 40),
    (40, 190, 190),
    (90, 90, 230),
)


def draw_counting_line(  # ترسم خط العدّ على نسخة من الإطار
    frame: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> np.ndarray:
    """Draw a normalized counting line on a copy of ``frame``.

    Coordinates run from 0 to 1. ``x`` is left to right and ``y`` is top to bottom.
    """
    image = np.ascontiguousarray(frame).copy()
    height, width = image.shape[:2]

    def point(x: float, y: float) -> tuple[int, int]:  
        px = int(round(float(x) * max(width - 1, 1)))
        py = int(round(float(y) * max(height - 1, 1)))
        return min(max(px, 0), max(width - 1, 0)), min(max(py, 0), max(height - 1, 0))

    start = point(x1, y1)
    end = point(x2, y2)
    thickness = max(2, int(round(width / 320)))
    cv2.line(image, start, end, (40, 220, 255), thickness, lineType=cv2.LINE_AA)
    radius = max(4, thickness * 2)
    cv2.circle(image, start, radius, (80, 220, 120), -1, lineType=cv2.LINE_AA)
    cv2.circle(image, end, radius, (60, 140, 255), -1, lineType=cv2.LINE_AA)
    return image


def color_for(track_id: int) -> tuple[int, int, int]:  # ترجع لوناً ثابتاً لكل رقم مسار
    """Return a stable BGR color for a track identity."""
    return PALETTE[int(track_id) % len(PALETTE)]


def annotate_frame(  # ترسم الصناديق والمسارات والأرقام فوق الإطار
    frame: np.ndarray,
    tracks: list[tuple],
    motion: MotionAnalyzer,
    *,
    line: tuple | None,
    show_trajectories: bool,
    show_ids: bool,
    show_conf: bool,
    show_speed: bool,
    meters_per_pixel: float,
    detections_in_frame: int,
    unique_tracks: int,
    crossings_in_frame: int,
) -> np.ndarray:
    """Draw tracking overlays. ``tracks`` items come from ``iter_tracks``."""
    output = frame.copy()
    if show_trajectories:
        for track_id, trail in motion.trails.items():
            if len(trail) < 2:
                continue
            points = np.array([[int(x), int(y)] for x, y in trail], dtype=np.int32)
            cv2.polylines(output, [points], False, color_for(track_id), 2)

    for xyxy, track_id, _class_id, confidence, class_name in tracks:
        x1, y1, x2, y2 = [int(round(float(value))) for value in xyxy]
        color = color_for(track_id if track_id is not None else 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label_parts: list[str] = []
        if show_ids and track_id is not None:
            label_parts.append(f"#{track_id}")
        label_parts.append(class_name or "object")
        if show_conf and confidence is not None:
            label_parts.append(f"{confidence:.2f}")
        if show_speed and track_id is not None:
            px_speed = motion.speed_px(track_id)
            from modules.motion_analysis import speed_kmh

            kmh = speed_kmh(px_speed, meters_per_pixel)
            if kmh is None:
                label_parts.append(f"{px_speed:.0f}px/s")
            else:
                label_parts.append(f"~{kmh:.1f}km/h est")
        label = " ".join(label_parts)
        (text_w, text_h), _baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - text_h - 8)
        cv2.rectangle(output, (x1, top), (x1 + text_w + 8, top + text_h + 8), color, -1)
        cv2.putText(
            output,
            label,
            (x1 + 4, top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if line is not None:
        start = (int(round(line[0][0])), int(round(line[0][1])))
        end = (int(round(line[1][0])), int(round(line[1][1])))
        cv2.line(output, start, end, (0, 220, 255), 2)

    hud = [
        f"الأجسام في الإطار: {detections_in_frame}",
        f"المسارات الفريدة: {unique_tracks}",
    ]
    if crossings_in_frame:
        hud.append(f"عبور في هذا الإطار: {crossings_in_frame}")
    try:
        output = draw_hud(output, hud)
    except Exception:
        cv2.putText(
            output,
            f"objects {detections_in_frame} | tracks {unique_tracks}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def draw_boxes_only(frame: np.ndarray, detections: list) -> np.ndarray:  # ترسم صناديق التصنيف فقط بدون تتبّع (لصفحة المقارنة)
    """Draw classification boxes without tracking, for the comparison page."""
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = [int(round(float(value))) for value in detection.xyxy]
        cv2.rectangle(output, (x1, y1), (x2, y2), (60, 76, 230), 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            output,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (60, 76, 230),
            1,
            cv2.LINE_AA,
        )
    return output
