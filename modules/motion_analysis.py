"""Motion direction, virtual-line crossing, and speed estimation."""
#تحليل الحركة والاتجاه والسرعة
from __future__ import annotations

import math
from collections import defaultdict, deque

from config import MIN_TRACK_OBSERVATIONS

Point = tuple[float, float]
Line = tuple[Point, Point]


def estimate_direction(points: list[Point] | deque, min_displacement: float = 5.0) -> str:  # تقدّر اتجاه الحركة من أول نقطة وآخر نقطة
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


def current_direction(points: list[Point] | deque, window: int = 8) -> str:  # ترجع الاتجاه الحالي من آخر نقاط المسار
    """Direction from the most recent trajectory points."""
    sequence = list(points)[-max(2, int(window)) :]
    return estimate_direction(sequence, min_displacement=3.0)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point, eps: float = 1e-6) -> bool:  # هل يتقاطع القطعتان فعلاً؟
    """Return True when two segments properly intersect."""

    def orient(a: Point, b: Point, c: Point) -> float:  # تحسب إشارة دوران ثلاث نقاط (لاختبار التقاطع)
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return o1 * o2 < -eps and o3 * o4 < -eps


def _point_on_segment(point: Point, start: Point, end: Point, eps: float = 1e-6) -> bool:  # هل النقطة تقع على القطعة المستقيمة؟
    """Return True when ``point`` lies on the finite segment from ``start`` to ``end``."""
    cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])
    if abs(cross) > eps:
        return False
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dot = (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    if dot < -eps:
        return False
    length_sq = dx * dx + dy * dy
    if length_sq <= eps:
        return math.hypot(point[0] - start[0], point[1] - start[1]) <= eps
    return dot <= length_sq + eps


def line_orientation(line: Line) -> str:  # ترجع اتجاه الخط: أفقي أو عمودي
    """``horizontal`` when the line runs at least as wide as it is tall."""
    dx = abs(float(line[1][0]) - float(line[0][0]))
    dy = abs(float(line[1][1]) - float(line[0][1]))
    return "horizontal" if dx >= dy else "vertical"


def crossing_motion(previous: Point, current: Point, line: Line) -> str | None:  # ترجع اتجاه العبور بالنسبة لعمود الخط
    """Direction along the line normal: up/down for a horizontal line, left/right otherwise.

    Image Y grows downward, so a negative ``dy`` is up.
    """
    dx = float(current[0]) - float(previous[0])
    dy = float(current[1]) - float(previous[1])
    if line_orientation(line) == "horizontal":
        if abs(dy) <= 1e-6:
            return None
        return "down" if dy > 0 else "up"
    if abs(dx) <= 1e-6:
        return None
    return "right" if dx > 0 else "left"


def detect_line_crossing(previous: Point, current: Point, line: Line) -> str | None:  # تكشف عبور الجسم لخط العدّ وترجع اتجاهه
    """Return the crossing direction when a segment meets the counting line.

    The label follows the line normal, not the longer image axis. A center
    that lands on the finite line, or that leaves it, counts as a crossing.
    """
    # العبور: تقاطع حركة المركز مع خط العدّ
    crossed = segments_intersect(previous, current, line[0], line[1])
    if not crossed:
        current_on = _point_on_segment(current, line[0], line[1])
        previous_on = _point_on_segment(previous, line[0], line[1])
        crossed = current_on != previous_on
    if not crossed:
        return None
    return crossing_motion(previous, current, line)


def path_speed_px_per_sec(points: list[Point] | deque, times: list[float] | deque) -> float:  # تحسب متوسط سرعة المسار بالبكسل في الثانية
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


def speed_kmh(px_per_sec: float, meters_per_pixel: float) -> float | None:  # تحوّل السرعة إلى كم/ساعة بمقياس يحدده المستخدم
    """Convert pixel speed using a user-supplied scale.

    The result is an estimate. It is not a calibrated measurement unless the
    camera is fixed and ``meters_per_pixel`` was measured in the same scene.
    """
    if meters_per_pixel is None or float(meters_per_pixel) <= 0:
        return None
    return float(px_per_sec) * float(meters_per_pixel) * 3.6


class MotionAnalyzer:  # تتابع المسارات والاتجاهات والسرعات وعبور الخط
    """Track trajectories, directions, speeds, and virtual-line crossings."""

    def __init__(  # تجهّز مخازن المسارات والأزمنة والعدّادات
        self,
        trail_length: int = 60,
        max_events: int = 2000,
        max_active_tracks: int = 4096,
        idle_frames: int = 1200,
    ) -> None:
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.times: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.first_center: dict[int, Point] = {}
        self.last_center: dict[int, Point] = {}
        self.track_class: dict[int, str] = {}
        self.last_frame: dict[int, int] = {}
        self.observations: dict[int, int] = defaultdict(int)
        self.crossed: set[tuple[int, str]] = set()
        self.crossing_counts: dict[str, int] = defaultdict(int)
        self.crossing_events: list[dict] = []
        self._final_directions: dict[str, int] = defaultdict(int)
        self.max_events = int(max_events)
        self.max_active_tracks = max(1, int(max_active_tracks))
        self.idle_frames = max(1, int(idle_frames))
        self._updates = 0

    def update(  # تحدّث مساراً واحداً وترجع اتجاهه والعبور إن حدث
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
        self.track_class[track_id] = class_name
        if track_id not in self.first_center:
            self.first_center[track_id] = center
        previous = self.last_center.get(track_id)
        self.trails[track_id].append(center)
        self.times[track_id].append(float(timestamp))
        self.observations[track_id] += 1
        self.last_center[track_id] = center
        self.last_frame[track_id] = int(frame_idx)
        direction = current_direction(self.trails[track_id])
        crossing = None
        confirmed = self.observations[track_id] >= MIN_TRACK_OBSERVATIONS
        # نعدّ العبور للمسار المؤكد فقط، ومرة واحدة لكل اتجاه
        if line is not None and previous is not None and confirmed:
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
        self._updates += 1
        if self._updates % 60 == 0 or len(self.first_center) > self.max_active_tracks:
            self.prune(int(frame_idx))
        return direction, crossing

    def prune(self, frame_idx: int) -> None:  # تحذف المسارات الخاملة بعد تسجيل اتجاهها
        """Drop idle trajectories after their overall direction has been recorded."""
        stale = [
            track_id
            for track_id, seen in self.last_frame.items()
            if int(frame_idx) - int(seen) > self.idle_frames
        ]
        already = set(stale)
        active_after = len(self.first_center) - len(already)
        if active_after > self.max_active_tracks:
            ordered = sorted(
                (track_id for track_id in self.last_frame if track_id not in already),
                key=lambda track_id: self.last_frame[track_id],
            )
            for track_id in ordered:
                stale.append(track_id)
                active_after -= 1
                if active_after <= self.max_active_tracks:
                    break
        for track_id in stale:
            self._finalize_track(track_id)

    def _finalize_track(self, track_id: int) -> None:  # تسجّل الاتجاه النهائي للمسار ثم تنظّف بياناته
        first = self.first_center.get(track_id)
        if first is not None and self.observations.get(track_id, 0) >= MIN_TRACK_OBSERVATIONS:
            last = self.last_center.get(track_id, first)
            self._final_directions[estimate_direction([first, last])] += 1
        self.trails.pop(track_id, None)
        self.times.pop(track_id, None)
        self.first_center.pop(track_id, None)
        self.last_center.pop(track_id, None)
        self.track_class.pop(track_id, None)
        self.observations.pop(track_id, None)
        self.last_frame.pop(track_id, None)
        if self.crossed:
            self.crossed = {key for key in self.crossed if key[0] != track_id}

    def speed_px(self, track_id: int) -> float:  # ترجع سرعة المسار بالبكسل في الثانية
        return path_speed_px_per_sec(self.trails.get(track_id, []), self.times.get(track_id, []))

    def direction_counts(self) -> dict[str, int]:  # تعدّ اتجاه كل مسار مؤكد مرة واحدة
        """Count each confirmed track once by its overall displacement.

        Tracks with fewer than ``MIN_TRACK_OBSERVATIONS`` are ignored, matching
        the unique-track summary.
        """
        counts: dict[str, int] = defaultdict(int, self._final_directions)
        for track_id, first in self.first_center.items():
            if self.observations.get(track_id, 0) < MIN_TRACK_OBSERVATIONS:
                continue
            last = self.last_center.get(track_id, first)
            counts[estimate_direction([first, last])] += 1
        return dict(counts)

    def track_rows(self, meters_per_pixel: float) -> list[dict]:  # تلخّص كل مسار ظهر في الجلسة
        """Summarize every track seen in this session."""
        rows = []
        for track_id, first in self.first_center.items():
            if self.observations.get(track_id, 0) < MIN_TRACK_OBSERVATIONS:
                continue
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
