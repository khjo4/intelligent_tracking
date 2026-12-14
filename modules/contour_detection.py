"""Contour extraction from a binary foreground mask."""
#استخراج الحواف من قناع المقدمة الثنائية
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class RegionBox:  # منطقة متحركة: مستطيل المحيط ومساحتها
    """A moving region described by its bounding rectangle and area."""

    x: int
    y: int
    w: int
    h: int
    area: float


def find_regions(mask: np.ndarray, min_area: float = 500.0) -> list[RegionBox]:  # تجد المناطق المتحركة التي مساحتها كافية
    """Return external contours whose area is at least ``min_area``.

    Small regions are treated as noise. The list is sorted from the largest
    region to the smallest.
    """
    if mask is None or mask.size == 0:
        return []
    binary = mask
    if binary.ndim == 3:
        binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = max(0.0, float(min_area))
    regions: list[RegionBox] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < minimum:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        regions.append(RegionBox(int(x), int(y), int(w), int(h), area))
    regions.sort(key=lambda region: region.area, reverse=True)
    return regions


def draw_regions(frame: np.ndarray, regions: list[RegionBox], color: tuple[int, int, int] = (80, 220, 120)) -> np.ndarray:  # ترسم مستطيلات حول المناطق المتحركة
    """Draw bounding rectangles for moving regions.

    The label uses the prefix ``motion`` so these boxes are not confused with
    classified YOLO detections.
    """
    output = frame.copy()
    for region in regions:
        cv2.rectangle(
            output,
            (region.x, region.y),
            (region.x + region.w, region.y + region.h),
            color,
            2,
        )
        cv2.putText(
            output,
            f"motion {int(region.area)}",
            (region.x, max(16, region.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return output
