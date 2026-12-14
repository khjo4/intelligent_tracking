"""Runtime versions and the cached CPU/GPU probe shown on the home page."""
#معلومات عن النظام
from __future__ import annotations

import functools
import importlib
import platform
from pathlib import Path

import cv2
import numpy as np

from config import ALLOWED_VIDEO_EXTENSIONS, REPORTS_DIR, UPLOADS_DIR, VIDEOS_DIR


def collect_runtime_info() -> dict[str, str]:  # تقرأ إصدارات المكتبات المثبتة
    """Read installed library versions at runtime."""
    info = {
        "Python": platform.python_version(),
        "OpenCV": cv2.__version__,
        "NumPy": np.__version__,
    }
    modules = {
        "Pandas": "pandas",
        "Streamlit": "streamlit",
        "Plotly": "plotly",
        "Matplotlib": "matplotlib",
        "Pillow": "PIL",
        "Supervision": "supervision",
        "Ultralytics": "ultralytics",
    }
    for label, module_name in modules.items():
        try:
            module = importlib.import_module(module_name)
            info[label] = str(getattr(module, "__version__", "مثبت"))
        except (ImportError, AttributeError, OSError):
            info[label] = "غير متاح"
    try:
        import torch

        info["PyTorch"] = torch.__version__
        info["CUDA"] = "متاح" if torch.cuda.is_available() else "غير متاح"
    except (ImportError, OSError, RuntimeError, AttributeError):
        info["PyTorch"] = "غير متاح"
        info["CUDA"] = "غير متاح"
    return info


@functools.lru_cache(maxsize=1)
def probe_compute_status() -> dict[str, str]:  # تحدّد حالة المعالج: CPU أو GPU
    """Return CPU or GPU status, computed once per process.

    The home page calls this on every rerun. Caching avoids initializing CUDA
    again just to paint the status strip.
    """
    try:
        import torch

        if torch.cuda.is_available():
            try:
                name = str(torch.cuda.get_device_name(0)).strip()
            except (RuntimeError, AttributeError, OSError):
                name = ""
            return {"label": "GPU", "detail": name or "CUDA متاح"}
        return {"label": "CPU", "detail": "CUDA غير متاح"}
    except (ImportError, OSError, RuntimeError, AttributeError):
        return {"label": "CPU", "detail": "PyTorch غير متاح"}


def _count_files(directory: Path, suffixes: set[str] | None) -> int:  # تعدّ الملفات الظاهرة وتتجاهل المخفية
    """Count visible files. Hidden names such as ``.gitkeep`` are skipped."""
    if not directory.is_dir():
        return 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    total = 0
    for path in entries:
        try:
            if not path.is_file() or path.name.startswith("."):
                continue
        except OSError:
            continue
        if suffixes is not None and path.suffix.lower() not in suffixes:
            continue
        total += 1
    return total


def storage_counts(  # تعدّ الفيديوهات والتقارير المحفوظة
    uploads: Path | None = None,
    videos: Path | None = None,
    reports: Path | None = None,
) -> dict[str, int]:
    """Count saved videos and reports, ignoring ``.gitkeep`` and other hidden files.

    Videos are allowed uploads plus processed files under ``outputs/videos``.
    Reports are every visible file in the reports folder.
    """
    upload_dir = UPLOADS_DIR if uploads is None else uploads
    video_dir = VIDEOS_DIR if videos is None else videos
    report_dir = REPORTS_DIR if reports is None else reports
    saved_videos = _count_files(upload_dir, ALLOWED_VIDEO_EXTENSIONS)
    saved_videos += _count_files(video_dir, ALLOWED_VIDEO_EXTENSIONS)
    return {
        "videos": saved_videos,
        "reports": _count_files(report_dir, None),
    }
