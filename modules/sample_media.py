"""Synthetic motion clips and the optional real traffic sample."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from config import SAMPLE_TRAFFIC_PATH, SAMPLE_TRAFFIC_URL


def generate_motion_sample(
    path: str | Path,
    width: int = 640,
    height: int = 360,
    frames: int = 80,
    fps: int = 20,
) -> Path:
    """Create a synthetic clip for classical motion methods.

    The moving rectangle and circle are not COCO objects. YOLO is not expected
    to classify them as people or vehicles.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() != ".avi":
        destination = destination.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("تعذر إنشاء الفيديو الاصطناعي")
    try:
        for index in range(int(frames)):
            frame = np.full((height, width, 3), 36, dtype=np.uint8)
            cv2.rectangle(frame, (0, 0), (width, 48), (70, 70, 70), thickness=-1)
            x = 20 + index * 6
            y = int(height * 0.28 + 36 * np.sin(index / 5.0))
            cv2.rectangle(frame, (x, y), (x + 80, y + 48), (40, 170, 240), thickness=-1)
            cx = width - 30 - index * 5
            cy = int(height * 0.72)
            cv2.circle(frame, (int(cx), int(cy)), 24, (80, 210, 90), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return destination


def download_traffic_sample(destination: Path | None = None, timeout: int = 60) -> Path:
    """Download the public Intel sample clip used only as a real-object demo."""
    target = Path(destination or SAMPLE_TRAFFIC_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SAMPLE_TRAFFIC_URL, headers={"User-Agent": "intelligent-tracking-coursework"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:
        raise RuntimeError(
            "تعذر تنزيل الفيديو النموذجي. تحقق من الإنترنت أو ارفع فيديوك الخاص."
        ) from exc
    if len(payload) < 100_000 or payload.lstrip()[:1] == b"<":
        raise RuntimeError("الملف المنزل ليس فيديو صالحاً")
    if len(payload) > 80_000_000:
        raise RuntimeError("حجم الفيديو النموذجي أكبر من المتوقع وتم إلغاء الحفظ")
    target.write_bytes(payload)
    return target
