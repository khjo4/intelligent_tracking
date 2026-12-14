"""Accumulative visit heatmap over a downscaled grid."""

from __future__ import annotations

import cv2
import numpy as np


class HeatmapAccumulator:
    """Add object centers and render a color heatmap.

    The accumulator stores raw visit counts. Blurring happens only when the
    image is rendered, so repeated frames do not blur the history more than once.
    """

    def __init__(self, width: int, height: int, scale: float = 0.25) -> None:  # تجهّز مصفوفة التجميع بحجم مصغّر
        self.source_width = max(1, int(width))
        self.source_height = max(1, int(height))
        self.width = max(8, int(round(self.source_width * float(scale))))
        self.height = max(8, int(round(self.source_height * float(scale))))
        self.sx = self.width / float(self.source_width)
        self.sy = self.height / float(self.source_height)
        self.acc = np.zeros((self.height, self.width), dtype=np.float32)
        self.total = 0

    def add_points(self, points: list[tuple[float, float]]) -> None:  # تضيف مراكز الأجسام إلى الخريطة
        """Increment a small disk around every center point."""
        if not points:
            return
        radius = 2 if min(self.width, self.height) > 24 else 1
        for x, y in points:
            xi = int(round(float(x) * self.sx))
            yi = int(round(float(y) * self.sy))
            if xi < 0 or yi < 0 or xi >= self.width or yi >= self.height:
                continue
            stamp = np.zeros_like(self.acc)
            cv2.circle(stamp, (xi, yi), radius, 1.0, thickness=-1)
            self.acc += stamp
            self.total += 1

    def _color(self) -> np.ndarray | None:  # تحوّل التجميع إلى صورة ملوّنة
        if self.total <= 0 or float(self.acc.max()) <= 0:
            return None
        blurred = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=5, sigmaY=5)
        peak = float(blurred.max())
        if peak <= 0:
            return None
        normalized = np.clip(blurred / peak * 255.0, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    def color_image(self, width: int | None = None, height: int | None = None) -> np.ndarray | None:# ترجع الخريطة بالحجم المطلوب، أو لا شيء إذا كانت فارغة
        """Return the heatmap at the requested size, or ``None`` when empty."""
        color = self._color()
        if color is None:
            return None
        target_w = self.source_width if width is None else int(width)
        target_h = self.source_height if height is None else int(height)
        if color.shape[1] != target_w or color.shape[0] != target_h:
            color = cv2.resize(color, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return color

    def overlay(self, frame_bgr: np.ndarray, alpha: float = 0.45) -> np.ndarray:  # تدمج الخريطة فوق الإطار بشفافية
        """Blend the heatmap over a BGR frame. An empty map returns a copy."""
        color = self.color_image(frame_bgr.shape[1], frame_bgr.shape[0])
        if color is None:
            return frame_bgr.copy()
        weight = float(np.clip(alpha, 0.0, 1.0))
        return cv2.addWeighted(frame_bgr, 1.0 - weight, color, weight, 0.0)
