"""Motion direction, virtual-line crossing, and speed estimation."""

from __future__ import annotations

import math
from collections import defaultdict, deque

Point = tuple[float, float]
Line = tuple[Point, Point]


def estimate_direction(points: list[Point] | deque, min_displacement: float = 5.0) -> str:
    """Estimate visual direction from the first and last points.

    Image coordinates increase downward, so a positive ``dy`` is ``down``.
    The result is one of: left, right, up, down, stationary, unknown.
    """
    sequence = list(points)
    if len(sequence) < 2:
        return "unknown"
    x1, y1 = sequence[0]
    x2, y2 = sequence[-1]
    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)
    if math.hypot(dx, dy) < float(min_displacement):
        return "stationary"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def current_direction(points: list[Point] | deque, window: int = 8) -> str:
    """Direction from the most recent trajectory points."""
    sequence = list(points)[-max(2, int(window)) :]
    return estimate_direction(sequence, min_displacement=3.0)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point, eps: float = 1e-6) -> bool:
    """Return True when two segments properly intersect."""

    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return o1 * o2 < -eps and o3 * o4 < -eps


def detect_line_crossing(previous: Point, current: Point, line: Line) -> str | None:
    """Return the movement direction when a segment crosses the counting line.

    The direction describes the object's motion (left/right/up/down), not an
    arbitrary sign of the line equation. Returns ``None`` when the path does
    not cross the finite line segment.
    """
    if not segments_intersect(previous, current, line[0], line[1]):
        return None
    direction = estimate_direction([previous, current], min_displacement=0.5)
    if direction in {"unknown", "stationary"}:
        return None
    return direction


def path_speed_px_per_sec(points: list[Point] | deque, times: list[float] | deque) -> float:
    """Average path speed in pixels per second over the stored history."""
    pts = list(points)
    stamps = list(times)
    if len(pts) < 2 or len(stamps) < 2:
        return 0.0
    distance = 0.0
    for start, end in zip(pts, pts[1:]):
        distance += math.hypot(end[0] - start[0], end[1] - start[1])
    dt = float(stamps[-1]) - float(stamps[0])
    if dt <= 1e-9:
        return 0.0
    return distance / dt


def speed_kmh(px_per_sec: float, meters_per_pixel: float) -> float | None:
    """Convert pixel speed using a user-supplied scale.

    The result is an estimate. It is not a calibrated measurement unless the
    camera is fixed and ``meters_per_pixel`` was measured in the same scene.
    """
    if meters_per_pixel is None or float(meters_per_pixel) <= 0:
        return None
    return float(px_per_sec) * float(meters_per_pixel) * 3.6


class MotionAnalyzer:
    """Track trajectories, directions, speeds, and virtual-line crossings."""

    def __init__(self, trail_length: int = 60, max_events: int = 2000) -> None:
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.times: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.first_center: dict[int, Point] = {}
        self.last_center: dict[int, Point] = {}
        self.track_class: dict[int, str] = {}
        self.crossed: set[tuple[int, str]] = set()
        self.crossing_counts: dict[str, int] = defaultdict(int)
        self.crossing_events: list[dict] = []
        self.max_events = int(max_events)

    def update(
        self,
        track_id: int,
        center: Point,
        timestamp: float,
        frame_idx: int,
        class_name: str,
        line: Line | None,
    ) -> tuple[str, str | None]:
        """Update one track and return ``(current_direction, crossing_or_none)``."""
        track_id = int(track_id)
        if track_id not in self.track_class:
            self.track_class[track_id] = class_name
        if track_id not in self.first_center:
            self.first_center[track_id] = center
        previous = self.last_center.get(track_id)
        self.trails[track_id].append(center)
        self.times[track_id].append(float(timestamp))
        self.last_center[track_id] = center
        direction = current_direction(self.trails[track_id])
        crossing = None
        if line is not None and previous is not None:
            crossed = detect_line_crossing(previous, center, line)
            key = (track_id, crossed or "")
            if crossed and key not in self.crossed:
                self.crossed.add(key)
                self.crossing_counts[crossed] += 1
                crossing = crossed
                if len(self.crossing_events) < self.max_events:
                    self.crossing_events.append(
                        {
                            "frame": int(frame_idx),
                            "time_sec": round(float(timestamp), 4),
                            "track_id": track_id,
                            "class_name": self.track_class[track_id],
                            "direction": crossed,
                        }
                    )
        return direction, crossing

    def speed_px(self, track_id: int) -> float:
        return path_speed_px_per_sec(self.trails.get(track_id, []), self.times.get(track_id, []))

    def direction_counts(self) -> dict[str, int]:
        """Count each track once by its overall displacement."""
        counts: dict[str, int] = defaultdict(int)
        for track_id, first in self.first_center.items():
            last = self.last_center.get(track_id, first)
            counts[estimate_direction([first, last])] += 1
        return dict(counts)

    def track_rows(self, meters_per_pixel: float) -> list[dict]:
        """Summarize every track seen in this session."""
        rows = []
        for track_id, first in self.first_center.items():
            last = self.last_center.get(track_id, first)
            px_speed = self.speed_px(track_id)
            kmh = speed_kmh(px_speed, meters_per_pixel)
            rows.append(
                {
                    "track_id": track_id,
                    "class_name": self.track_class.get(track_id, ""),
                    "direction": estimate_direction([first, last]),
                    "current_direction": current_direction(self.trails.get(track_id, [])),
                    "speed_px_s": round(px_speed, 3),
                    "speed_kmh_est": None if kmh is None else round(kmh, 3),
                    "points": len(self.trails.get(track_id, [])),
                }
            )
        rows.sort(key=lambda row: row["track_id"])
        return rows
