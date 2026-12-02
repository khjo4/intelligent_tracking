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


def color_for(track_id: int) -> tuple[int, int, int]:
    """Return a stable BGR color for a track identity."""
    return PALETTE[int(track_id) % len(PALETTE)]


def annotate_frame(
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


def draw_boxes_only(frame: np.ndarray, detections: list) -> np.ndarray:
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
