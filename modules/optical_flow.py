"""Lucas-Kanade sparse flow and Farneback dense optical flow."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(frame: np.ndarray) -> np.ndarray:  # تحوّل الإطار إلى رمادي 8 بت
    """Convert a BGR or gray frame to an 8-bit gray image."""
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def farneback_flow(  # تحسب التدفق البصري الكثيف بطريقة فارنباك
    prev_gray: np.ndarray,
    gray: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> np.ndarray:
    """Compute dense Farneback flow. The result has shape (H, W, 2)."""
    if prev_gray.shape != gray.shape:
        raise ValueError("إطارا التدفق البصري يجب أن يكونا بالمقاس نفسه")
    poly = 5 if int(poly_n) not in (5, 7) else int(poly_n)
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        gray,
        None,
        pyr_scale=float(pyr_scale),
        levels=max(1, int(levels)),
        winsize=max(3, int(winsize)),
        iterations=max(1, int(iterations)),
        poly_n=poly,
        poly_sigma=float(poly_sigma),
        flags=0,
    )


def flow_to_color(flow: np.ndarray) -> np.ndarray:  # تلوّن حقل التدفق حسب الاتجاه والشدة
    """Color-code a dense flow field with the HSV convention.

    Hue represents direction and value represents magnitude.
    """
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (angle * 180.0 / np.pi / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def farneback_visual(prev_gray: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ترجع صورة فارنباك والتدفق الخام
    """Return ``(visualization, raw_flow)`` for Farneback flow."""
    flow = farneback_flow(prev_gray, gray)
    return flow_to_color(flow), flow


def lucas_kanade(  # تتبّع نقاط مميزة بطريقة لوكاس-كاناده
    prev_gray: np.ndarray,
    gray: np.ndarray,
    max_corners: int = 200,
    quality: float = 0.01,
    min_distance: float = 7.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Track sparse features with pyramidal Lucas-Kanade.

    Returns previous points, next points, and the status array. All three are
    ``None`` when the first frame has no usable corners.
    """
    points = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max(1, int(max_corners)),
        qualityLevel=float(quality),
        minDistance=float(min_distance),
        blockSize=7,
    )
    if points is None:
        return None, None, None
    next_points, status, _error = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    return points, next_points, status


def lucas_kanade_visual(  # ترسم متجهات لوكاس-كاناده وترجعها
    frame_bgr: np.ndarray,
    prev_gray: np.ndarray,
    gray: np.ndarray,
    max_corners: int = 200,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Draw Lucas-Kanade motion vectors and return the vectors as tuples."""
    visual = frame_bgr.copy()
    points, next_points, status = lucas_kanade(prev_gray, gray, max_corners=max_corners)
    vectors: list[tuple[float, float, float, float]] = []
    if points is None or next_points is None or status is None:
        return visual, vectors
    for start, end, ok in zip(points.reshape(-1, 2), next_points.reshape(-1, 2), status.reshape(-1)):
        if not ok:
            continue
        x0, y0 = float(start[0]), float(start[1])
        x1, y1 = float(end[0]), float(end[1])
        vectors.append((x0, y0, x1, y1))
        cv2.arrowedLine(
            visual,
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            (0, 220, 255),
            2,
            tipLength=0.3,
        )
    return visual, vectors
