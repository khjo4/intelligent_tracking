"""MOG2 and KNN background subtraction."""
#طرح الخلفية باستخدام MOG2 و KNN
from __future__ import annotations

import cv2
import numpy as np


def create_subtractor(  # تنشئ نموذج طرح الخلفية (MOG2 أو KNN)
    method: str,
    history: int = 500,
    var_threshold: float = 16.0,
    detect_shadows: bool = True,
):
    """Create a MOG2 or KNN background subtractor.

    MOG2 models each pixel with a mixture of Gaussians. KNN compares the
    current pixel with a history of recent samples. Shadow pixels, when
    enabled, are marked with the value 127 instead of 255.
    """
    kind = (method or "MOG2").upper()
    history = max(1, int(history))
    if kind == "KNN":
        return cv2.createBackgroundSubtractorKNN(
            history=history,
            dist2Threshold=400.0,
            detectShadows=bool(detect_shadows),
        )
    if kind != "MOG2":
        raise ValueError("طريقة طرح الخلفية يجب أن تكون MOG2 أو KNN")
    return cv2.createBackgroundSubtractorMOG2(
        history=history,
        varThreshold=float(var_threshold),
        detectShadows=bool(detect_shadows),
    )


def foreground_mask(  # تحدّث النموذج وترجع قناع الجسم المتحرك
    subtractor,
    frame: np.ndarray,
    threshold: int = 200,
) -> np.ndarray:
    """Update a subtractor and return a binary foreground mask.

    Values below ``threshold`` are removed so gray shadow pixels do not become
    objects. The default of 200 keeps the white foreground and drops shadows.
    """
    raw = subtractor.apply(frame)
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    level = int(np.clip(int(threshold), 0, 255))
    _, binary = cv2.threshold(raw, level, 255, cv2.THRESH_BINARY)
    return binary


class BackgroundModels:  # تجمع نموذجَي MOG2 وKNN لنفس البث
    """Hold one MOG2 model and one KNN model for the same stream."""

    def __init__(  # تهيّئ النموذجين بنفس الإعدادات
        self,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = True,
    ) -> None:
        self.history = int(history)
        self.var_threshold = float(var_threshold)
        self.detect_shadows = bool(detect_shadows)
        self.mog2 = create_subtractor("MOG2", history, var_threshold, detect_shadows)
        self.knn = create_subtractor("KNN", history, var_threshold, detect_shadows)

    def apply(self, frame: np.ndarray, method: str, threshold: int = 200) -> np.ndarray:  # تحدّث النموذج المطلوب فقط وترجع قناعه
        """Update only the requested model and return its binary mask."""
        subtractor = self.knn if method.upper() == "KNN" else self.mog2
        return foreground_mask(subtractor, frame, threshold)

    def apply_both(self, frame: np.ndarray, threshold: int = 200) -> tuple[np.ndarray, np.ndarray]:  # تحدّث النموذجين معاً (لصفحة المقارنة)
        """Update both models. Used by the comparison laboratory."""
        return (
            foreground_mask(self.mog2, frame, threshold),
            foreground_mask(self.knn, frame, threshold),
        )
