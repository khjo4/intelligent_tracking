"""Morphological operations on foreground masks and binary images."""
#عمليات شكلية على القناعات والصور الثنائية
from __future__ import annotations

import cv2
import numpy as np

from modules.image_filters import odd_kernel


def _as_mask(image: np.ndarray) -> np.ndarray:  # تحوّل الصورة إلى قناع رمادي uint8
    if image is None or image.size == 0:
        raise ValueError("لا يوجد قناع لتطبيق العملية الشكلية")
    mask = image
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.dtype != np.uint8:
        mask = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return mask


def structuring_element(ksize: int) -> np.ndarray:  # تنشئ عنصر بناء بيضوياً بحجم فردي
    """Create an elliptical structuring element with an odd size."""
    size = odd_kernel(ksize, 1, 31)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def apply_morphology(mask: np.ndarray, operation: str, ksize: int = 5) -> np.ndarray:  # تطبّق التآكل أو التمدد أو الفتح أو الإغلاق
    """Apply erosion, dilation, opening, or closing.

    Opening removes small bright noise. Closing fills small holes. Erosion
    shrinks foreground regions and dilation expands them.
    """
    binary = _as_mask(mask)
    kind = (operation or "none").strip().lower()
    if kind in {"none", "بدون", ""}:
        return binary
    kernel = structuring_element(ksize)
    if kind == "erode":
        return cv2.erode(binary, kernel, iterations=1)
    if kind == "dilate":
        return cv2.dilate(binary, kernel, iterations=1)
    if kind == "open":
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if kind == "close":
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    raise ValueError(f"عملية شكلية غير معروفة: {operation}")
