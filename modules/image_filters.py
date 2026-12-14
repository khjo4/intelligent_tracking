"""Spatial filters used by the image-processing laboratory and the video pipeline."""

from __future__ import annotations

import cv2
import numpy as np


def odd_kernel(value: int, minimum: int = 1, maximum: int = 31) -> int:  # تجعل حجم النواة فردياً ضمن الحدود
    """Clamp a kernel size to an odd integer inside the accepted range."""
    size = int(value)
    size = max(minimum, min(maximum, size))
    if size % 2 == 0:
        size += 1 if size < maximum else -1
    return max(minimum, size)


def apply_filter(frame: np.ndarray, name: str, params: dict | None = None) -> np.ndarray:
    """Apply Gaussian, median, or bilateral filtering.

    ``none`` returns the original array without copying. Any other supported
    filter returns a new image. Median and bilateral filters expect an 8-bit
    image, so other dtypes are scaled into that range first.
    """
    if frame is None or frame.size == 0:
        raise ValueError("لا توجد صورة لتطبيق المرشح")
    params = params or {}
    kind = (name or "none").strip().lower()
    if kind in {"none", "بدون", ""}:
        return frame

    image = frame
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if kind == "gaussian":
        size = odd_kernel(params.get("gaussian_ksize", 5), 1, 31)
        sigma = float(params.get("gaussian_sigma", 0.0))
        return cv2.GaussianBlur(image, (size, size), sigmaX=sigma, sigmaY=sigma)
    if kind == "median":
        size = odd_kernel(params.get("median_ksize", 5), 3, 31)
        return cv2.medianBlur(image, size)
    if kind == "bilateral":
        diameter = int(np.clip(int(params.get("bilateral_d", 9)), 1, 25))
        sigma_color = float(params.get("bilateral_sigma_color", 75.0))
        sigma_space = float(params.get("bilateral_sigma_space", 75.0))
        return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)
    raise ValueError(f"مرشح غير معروف: {name}")
