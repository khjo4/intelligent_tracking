"""Unique object counts that do not increment again for the same track."""

from __future__ import annotations

from collections import defaultdict

from config import VEHICLE_CLASSES


class ObjectCounter:
    """Count detections per frame and unique track identities per class."""

    def __init__(self, max_timeline: int = 2000, max_seen: int = 8000, idle_frames: int = 1200) -> None:
        self._seen: dict[int, str] = {}
        self._last_frame: dict[int, int] = {}
        self.class_counts: dict[str, int] = defaultdict(int)
        self.frequency: dict[str, int] = defaultdict(int)
        self.total_detections = 0
        self._unique_total = 0
        self.timeline: list[dict] = []
        self._origin: float | None = None
        self._timeline_limit = max(2, int(max_timeline))
        self._max_seen = max(1, int(max_seen))
        self._idle_frames = max(1, int(idle_frames))

    def observe_detection(self, class_name: str) -> None:
        """Count one detection box. The same object is counted on every frame."""
        self.total_detections += 1
        self.frequency[str(class_name)] += 1

    def observe_track(self, track_id: int, class_name: str, frame_idx: int | None = None) -> None:
        """Count a track identity once, keeping the class from its first frame."""
        track_id = int(track_id)
        if frame_idx is not None:
            self._last_frame[track_id] = int(frame_idx)
        if track_id in self._seen:
            return
        self._seen[track_id] = str(class_name)
        self.class_counts[str(class_name)] += 1
        self._unique_total += 1

    def prune_tracks(self, frame_idx: int) -> None:
        """Forget idle identities after their class has already been counted.

        The class totals stay. An identity is dropped only after it has been
        idle longer than the tracker is expected to revive it, or when the
        hot map exceeds ``max_seen``. A later reuse of that id is treated as
        a new track.
        """
        stale = [
            track_id
            for track_id, seen in self._last_frame.items()
            if int(frame_idx) - int(seen) > self._idle_frames
        ]
        already = set(stale)
        active_after = len(self._seen) - len(already & set(self._seen))
        if active_after > self._max_seen:
            ordered = sorted(
                (track_id for track_id in self._last_frame if track_id not in already),
                key=lambda track_id: self._last_frame[track_id],
            )
            for track_id in ordered:
                stale.append(track_id)
                active_after -= 1
                if active_after <= self._max_seen:
                    break
        for track_id in stale:
            self._seen.pop(track_id, None)
            self._last_frame.pop(track_id, None)

    @property
    def unique_total(self) -> int:
        return self._unique_total

    def summary(self) -> dict[str, int]:
        """Aggregate the classes required by the dashboard."""

        def count(name: str) -> int:
            return int(self.class_counts.get(name, 0))

        vehicles = sum(count(name) for name in VEHICLE_CLASSES)
        return {
            "people": count("person"),
            "cars": count("car"),
            "motorcycles": count("motorcycle"),
            "buses": count("bus"),
            "trucks": count("truck"),
            "bicycles": count("bicycle"),
            "dogs": count("dog"),
            "cats": count("cat"),
            "vehicles": vehicles,
            "buses_trucks": count("bus") + count("truck"),
        }

    def add_timeline(self, frame_idx: int, timestamp: float, detections_in_frame: int) -> None:
        """Append one real measurement for this processed frame."""
        if self._origin is None:
            self._origin = float(timestamp)
        totals = self.summary()
        self.timeline.append(
            {
                "frame": int(frame_idx),
                "time_sec": round(float(timestamp) - self._origin, 4),
                "detections": int(detections_in_frame),
                "unique_cumulative": self.unique_total,
                "people": totals["people"],
                "vehicles": totals["vehicles"],
            }
        )
        if len(self.timeline) > self._timeline_limit:
            # Keep a sample of the whole run instead of only the latest frames.
            self.timeline = self.timeline[::2]
            if len(self.timeline) > self._timeline_limit:
                del self.timeline[: len(self.timeline) - self._timeline_limit]
        if frame_idx % 60 == 0 or len(self._seen) > self._max_seen:
            self.prune_tracks(int(frame_idx))
