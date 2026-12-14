"""Synthetic motion clips and the optional real traffic sample."""
#فيديو تجريبي لطرق الحركة الكلاسيكية
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from config import SAMPLE_TRAFFIC_PATH, SAMPLE_TRAFFIC_URL

MAX_SAMPLE_BYTES = 80_000_000
MIN_SAMPLE_BYTES = 100_000
_CHUNK_BYTES = 64 * 1024


def generate_motion_sample(  # تنشئ فيديو تجريبياً لطرق الحركة الكلاسيكية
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


def sample_is_ready(path: Path) -> bool:  # هل الملف المنزَّل فيديو صالح؟
    """True when a previous download is already a usable video file."""
    try:
        return path.is_file() and path.stat().st_size >= MIN_SAMPLE_BYTES
    except OSError:
        return False


def ensure_traffic_sample(destination: Path | None = None, timeout: int = 60) -> Path:  # ترجع فيديو الشارع وتنزّله مرة واحدة
    """Return the street sample, downloading it once into ``assets``."""
    target = Path(destination or SAMPLE_TRAFFIC_PATH)
    if sample_is_ready(target):
        return target
    return download_traffic_sample(target, timeout=timeout)


def download_traffic_sample(destination: Path | None = None, timeout: int = 60) -> Path:  # تنزّل فيديو الشارع النموذجي المحدد
    """Download the pinned street-level clip used as a real-object demo.

    A file that is already present and large enough is reused. The clip is
    stored under ``assets`` and is not copied into ``uploads``.

    The body is streamed and discarded as soon as it exceeds the size cap,
    so a hostile or unexpected response is not buffered in memory.
    """
    target = Path(destination or SAMPLE_TRAFFIC_PATH)
    if sample_is_ready(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        SAMPLE_TRAFFIC_URL,
        headers={"User-Agent": "intelligent-tracking-coursework"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            _stream_sample(response, partial)
        os.replace(partial, target)
    except RuntimeError:
        partial.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "تعذر تنزيل الفيديو النموذجي. تحقق من الإنترنت أو ارفع فيديوك الخاص."
        ) from exc
    return target


def _stream_sample(response, partial: Path) -> None:  # تحفظ البث المنزَّل في ملف مؤقت مع فحص الحجم
    length = response.headers.get("Content-Length") if getattr(response, "headers", None) else None
    if length:
        try:
            announced = int(length)
        except ValueError as exc:
            raise RuntimeError("تعذر قراءة حجم الفيديو النموذجي") from exc
        if announced > MAX_SAMPLE_BYTES:
            raise RuntimeError("حجم الفيديو النموذجي أكبر من المتوقع وتم إلغاء الحفظ")
    written = 0
    first = b""
    try:
        with partial.open("wb") as handle:
            while True:
                chunk = response.read(_CHUNK_BYTES)
                if not chunk:
                    break
                if not first:
                    first = chunk[:16]
                    if first.lstrip()[:1] == b"<":
                        raise RuntimeError("الملف المنزل ليس فيديو صالحاً")
                written += len(chunk)
                if written > MAX_SAMPLE_BYTES:
                    raise RuntimeError("حجم الفيديو النموذجي أكبر من المتوقع وتم إلغاء الحفظ")
                handle.write(chunk)
    except RuntimeError:
        partial.unlink(missing_ok=True)
        raise
    if written < MIN_SAMPLE_BYTES:
        partial.unlink(missing_ok=True)
        raise RuntimeError("الملف المنزل ليس فيديو صالحاً")
