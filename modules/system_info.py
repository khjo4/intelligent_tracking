"""Runtime versions shown on the about page. Nothing here is hard-coded."""

from __future__ import annotations

import importlib
import platform

import cv2
import numpy as np


def collect_runtime_info() -> dict[str, str]:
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
