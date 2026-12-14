"""Unique object counts that do not increment again for the same track."""

from __future__ import annotations

from collections import defaultdict

from config import MIN_TRACK_OBSERVATIONS, VEHICLE_CLASSES


class ObjectCounter:  # تعدّ الكشوفات في الإطار والمسارات الفريدة لكل صنف
    """Count detections per frame and unique track identities per class."""

    def __init__(  # تجهّز الأصوات والعدّادات وحدود الذاكرة
        self,
        max_timeline: int = 2000,
        max_seen: int = 8000,
        idle_frames: int = 1200,
        min_observations: int = MIN_TRACK_OBSERVATIONS,
    ) -> None:
        self._votes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._observations: dict[int, int] = defaultdict(int)
        self._stable: dict[int, str] = {}
        self._last_frame: dict[int, int] = {}
        self._archived_counts: dict[str, int] = defaultdict(int)
        self._archived_total = 0
        self.frequency: dict[str, int] = defaultdict(int)
        self.total_detections = 0
        self.timeline: list[dict] = []
        self._origin: float | None = None
        self._timeline_limit = max(2, int(max_timeline))
        self._max_seen = max(1, int(max_seen))
        self._idle_frames = max(1, int(idle_frames))
        self._min_observations = max(1, int(min_observations))

    def observe_detection(self, class_name: str) -> None:  # تعدّ صندوق كشف واحد
        """Count one detection box. The same object is counted on every frame."""
        self.total_detections += 1
        self.frequency[str(class_name)] += 1

    def observe_track(self, track_id: int, class_name: str, frame_idx: int | None = None) -> None:  # تسجّل صوتاً لصنف المسار
        """Record one class vote. The majority is read later, not frozen here."""
        track_id = int(track_id)
        name = str(class_name)
        self._votes[track_id][name] += 1
        self._observations[track_id] += 1
        if frame_idx is not None:
            self._last_frame[track_id] = int(frame_idx)

    def is_confirmed(self, track_id: int) -> bool:  # هل للمسار ملاحظات كافية ليُعدّ جسماً حقيقياً؟
        """True once the track has enough observations to be a real object."""
        return int(self._observations.get(int(track_id), 0)) >= self._min_observations

    def majority_class(self, track_id: int) -> str:  # ترجع الصنف الأكثر أصواتاً للمسار
        """Return the class with the most votes, keeping a tie on the previous label."""
        track_id = int(track_id)
        votes = self._votes.get(track_id) or {}
        if not votes:
            return self._stable.get(track_id, "")
        best = max(votes.values())
        leaders = [name for name, count in votes.items() if count == best]
        previous = self._stable.get(track_id)
        chosen = previous if previous in leaders else min(leaders)
        self._stable[track_id] = chosen
        return chosen

    def prune_tracks(self, frame_idx: int) -> None:  # تنسى المسارات الخاملة بعد أرشفة صنفها
        """Forget idle identities after a confirmed class has been archived.

        Confirmed totals stay. A short track that never reached the minimum
        length is dropped without being counted. A later reuse of that id is
        a new track.
        """
        stale = [
            track_id
            for track_id, seen in self._last_frame.items()
            if int(frame_idx) - int(seen) > self._idle_frames
        ]
        already = set(stale)
        active_after = len(self._observations) - len(already & set(self._observations))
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
            self._archive(track_id)

    def _archive(self, track_id: int) -> None:  # تؤرشف صنف المسار المؤكد وتحذف بياناته
        if self.is_confirmed(track_id):
            self._archived_counts[self.majority_class(track_id)] += 1
            self._archived_total += 1
        self._votes.pop(track_id, None)
        self._observations.pop(track_id, None)
        self._stable.pop(track_id, None)
        self._last_frame.pop(track_id, None)

    @property
    def class_counts(self) -> dict[str, int]:  # ترجع عدد المسارات المؤكدة لكل صنف
        """Majority class of each confirmed track, including archived ones."""
        counts: dict[str, int] = defaultdict(int, self._archived_counts)
        for track_id, seen in self._observations.items():
            if int(seen) < self._min_observations:
                continue
            counts[self.majority_class(track_id)] += 1
        return {name: int(value) for name, value in counts.items() if int(value)}

    @property
    def unique_total(self) -> int:  # ترجع مجموع المسارات الفريدة المؤكدة
        live = sum(1 for seen in self._observations.values() if int(seen) >= self._min_observations)
        return self._archived_total + live

    def summary(self) -> dict[str, int]:  # تجمع الأعداد المطلوبة للوحة النتائج
        """Aggregate the classes required by the dashboard."""
        counts = self.class_counts

        def count(name: str) -> int:  # ترجع عدد صنف معيّن
            return int(counts.get(name, 0))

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

    def add_timeline(self, frame_idx: int, timestamp: float, detections_in_frame: int) -> None:  # تضيف نقطة قياس لهذا الإطار في الخط الزمني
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
        if frame_idx % 60 == 0 or len(self._observations) > self._max_seen:
            self.prune_tracks(int(frame_idx))
