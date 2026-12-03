"""Runtime versions shown on the about page, plus a cached CPU/GPU probe.

Nothing here is hard-coded. The CUDA check is cached so the home page can
read it on every rerun without importing the rest of the runtime table or
probing the device again.
"""

from __future__ import annotations

import importlib
import platform

import cv2
import numpy as np

_CUDA_PROBED = False
_CUDA_AVAILABLE = False


def reset_cuda_cache() -> None:
    """Forget the cached CUDA probe. Tests use this between cases."""
    global _CUDA_PROBED, _CUDA_AVAILABLE
    _CUDA_PROBED = False
    _CUDA_AVAILABLE = False


def cuda_available() -> bool:
    """Return whether PyTorch can see a CUDA device.

    The first call imports PyTorch and queries CUDA. Later calls reuse that
    result so a page render does not pay the probe again.
    """
    global _CUDA_PROBED, _CUDA_AVAILABLE
    if _CUDA_PROBED:
        return _CUDA_AVAILABLE
    available = False
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except (ImportError, OSError, RuntimeError, AttributeError):
        available = False
    _CUDA_AVAILABLE = available
    _CUDA_PROBED = True
    return available


def describe_compute_device(*, prefer_gpu: bool = False) -> tuple[str, str]:
    """Return ``(device, note)`` for the device inference will use.

    ``device`` is ``GPU`` only when CUDA is available and the caller asked to
    use it. The note says whether a GPU is present. This does not build the
    full library-version table.
    """
    cuda = cuda_available()
    if cuda and prefer_gpu:
        return "GPU", "CUDA متاح"
    if cuda:
        return "CPU", "GPU متاح"
    return "CPU", "GPU غير متاح"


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
    except (ImportError, OSError, RuntimeError, AttributeError):
        info["PyTorch"] = "غير متاح"
    info["CUDA"] = "متاح" if cuda_available() else "غير متاح"
    return info
