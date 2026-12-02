"""Unique object counts that do not increment again for the same track."""

from __future__ import annotations

from collections import defaultdict

from config import VEHICLE_CLASSES


class ObjectCounter:
    """Count detections per frame and unique track identities per class."""

    def __init__(self) -> None:
        self._seen: dict[int, str] = {}
        self.class_counts: dict[str, int] = defaultdict(int)
        self.frequency: dict[str, int] = defaultdict(int)
        self.total_detections = 0
        self.timeline: list[dict] = []
        self._origin: float | None = None

    def observe_detection(self, class_name: str) -> None:
        """Count one detection box. The same object is counted on every frame."""
        self.total_detections += 1
        self.frequency[str(class_name)] += 1

    def observe_track(self, track_id: int, class_name: str) -> None:
        """Count a track identity once, keeping the class from its first frame."""
        track_id = int(track_id)
        if track_id in self._seen:
            return
        self._seen[track_id] = str(class_name)
        self.class_counts[str(class_name)] += 1

    @property
    def unique_total(self) -> int:
        return len(self._seen)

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
