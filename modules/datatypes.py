"""Small data containers shared by detection and tracking."""
#كشوف الأجسام والمسارات
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Detection:
    """One object detection in absolute pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
