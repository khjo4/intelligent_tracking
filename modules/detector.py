"""YOLO object detection wrapper. Inference defaults to the CPU."""

from __future__ import annotations

import logging
import re
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np

from config import ALLOWED_MODEL_NAMES, MODELS_DIR, PROJECT_ROOT
from modules.datatypes import Detection
from modules.errors import ModelLoadError, ModelPathError

logger = logging.getLogger(__name__)


def coerce_bgr_uint8(frame: np.ndarray) -> np.ndarray:  # تحوّل الصورة إلى BGR من نوع uint8
    """Return a contiguous BGR ``uint8`` image.

    Ultralytics treats a numpy frame as BGR and swaps the channels itself.
    A float array, a gray frame, or a 4-channel OpenCV frame (BGRA) otherwise
    reaches the model with the wrong colors, and the names it returns are not
    the objects in the scene. A 3-channel ``uint8`` frame is left in BGR;
    OpenCV already decoded it that way.
    """
    image = np.asarray(frame)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("الإطار يجب أن يكون صورة ملونة")
    if image.dtype != np.uint8:
        values = image.astype(np.float32)
        peak = float(np.nanmax(values)) if values.size else 0.0
        if peak <= 1.0:
            values = values * 255.0
        image = np.clip(values, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def class_name_from_model(names, class_id: int | None) -> str:  # ترجع اسم الصنف من أسماء النموذج حسب رقمه
    """Look up one id in ``model.names``. The id is not a position in a filtered list."""
    if class_id is None:
        return "unknown"
    index = int(class_id)
    if isinstance(names, dict):
        return str(names.get(index, index))
    if isinstance(names, (list, tuple)) and 0 <= index < len(names):
        return str(names[index])
    return str(index)


def _as_numpy(value) -> np.ndarray:  # تحوّل القيمة إلى مصفوفة numpy
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)
_DETECTORS: dict[str, "ObjectDetector"] = {}
_REGISTRY_LOCK = threading.Lock()
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}\.pt$")


def resolve_device(prefer_gpu: bool) -> str:  # تختار المعالج: GPU فقط إذا طُلب وكان متوفراً
    """Use CUDA only when the user asks for it and a GPU is actually available."""
    if prefer_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
        except (ImportError, OSError, RuntimeError, AttributeError):
            logger.info("CUDA was requested but PyTorch CUDA is not available")
    return "cpu"


def resolve_model_path(value: str | Path | None) -> Path:  # تتأكد أن مسار النموذج داخل مجلد models المسموح
    """Map a model selection to an allowlisted file inside ``models/``.

    Bare official names such as ``yolo11n.pt`` are accepted and stored under
    ``models/``. Absolute paths, ``..`` segments, and any name that is not on
    the allowlist are rejected before Ultralytics can open them.
    """
    raw = "" if value is None else str(value).strip()
    if not raw or "\x00" in raw or any(ord(character) < 32 for character in raw):
        raise ModelPathError("مسار النموذج غير صالح")
    candidate = Path(raw)
    if any(part == ".." for part in candidate.parts):
        raise ModelPathError("مسار النموذج غير مسموح")
    name = candidate.name
    if name not in ALLOWED_MODEL_NAMES or _MODEL_NAME_RE.fullmatch(name) is None:
        raise ModelPathError("اسم النموذج غير مسموح. اختر أحد نماذج YOLO11 داخل مجلد models")
    root = MODELS_DIR.resolve()
    if len(candidate.parts) == 1:
        return root / name
    try:
        resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    except OSError as exc:
        raise ModelPathError("مسار النموذج غير صالح") from exc
    if resolved.parent != root:
        raise ModelPathError("يجب أن يبقى النموذج داخل مجلد models")
    return root / name


def model_choices() -> list[str]:  # ترجع قائمة النماذج التي يمكن اختيارها
    """Return the selectable model paths, all inside ``models/``."""
    root = MODELS_DIR.resolve()
    return [str(root / name) for name in ALLOWED_MODEL_NAMES]


def coerce_model_path(value: str | Path | None) -> str:  # ترجع مسار نموذج آمن أو النموذج الافتراضي
    """Return a safe model path, falling back to the bundled default."""
    try:
        return str(resolve_model_path(value))
    except ModelPathError:
        return str(MODELS_DIR.resolve() / ALLOWED_MODEL_NAMES[0])


class ObjectDetector:  # كاشف YOLO يحمّل النموذج عند أول استخدام
    """Lazy-loaded Ultralytics YOLO detector."""

    def __init__(self, model_path: str) -> None:  # تحفظ مسار النموذج وتجهّز القفل
        self.model_path = str(resolve_model_path(model_path))
        self._model = None
        self.last_device = "cpu"
        self._lock = threading.Lock()

    @property
    def model(self):  # ترجع النموذج وتحمّله إذا لم يكن محمّلاً
        self.load()
        return self._model

    def load(self):  # تحمّل الأوزان وتنزّلها عند أول استخدام
        """Load weights, downloading an official checkpoint on first use."""
        with self._lock:
            return self._load_unlocked()

    def _load_unlocked(self):  # تحمّل النموذج فعلياً (داخل القفل)
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "تعذر استيراد Ultralytics. ثبّت المتطلبات ثم أعد تشغيل التطبيق."
            ) from exc
        try:
            self._model = self._load_yolo(YOLO)
        except (ModelLoadError, ModelPathError):
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelLoadError(
                "تعذر تحميل نموذج YOLO. تحقق من المسار، ومن اتصال الإنترنت عند أول تنزيل للأوزان. "
                f"التفاصيل: {exc}"
            ) from exc
        return self._model

    def _load_yolo(self, yolo_cls):  # تفتح ملف YOLO أو تنزّله إذا لم يوجد
        path = resolve_model_path(self.model_path)
        self.model_path = str(path)
        if path.is_file() and path.stat().st_size > 0:
            return yolo_cls(str(path))
        # Only the bare official filename is handed to Ultralytics for download.
        model = yolo_cls(path.name)
        downloaded = getattr(model, "ckpt_path", None)
        if downloaded:
            source = Path(str(downloaded))
            if source.is_file() and source.resolve() != path:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.is_file():
                    shutil.copy(source, path)
                    return yolo_cls(str(path))
        return model

    def class_name(self, class_id: int | None) -> str:  # ترجع اسم الصنف من النموذج المحمّل
        """Resolve a class index through the loaded model names."""
        if class_id is None or self._model is None:
            return "unknown"
        return class_name_from_model(self._model.names, class_id)

    def _indices(self, class_names: list[str] | None) -> list[int] | None:  # تحوّل أسماء الأصناف المطلوبة إلى أرقامها
        if class_names is None:
            return None
        names = self._model.names
        if isinstance(names, dict):
            items = names.items()
        else:
            items = enumerate(names)
        lookup = {str(label).strip().casefold(): int(index) for index, label in items}
        indices = []
        for name in class_names:
            index = lookup.get(str(name).strip().casefold())
            if index is not None:
                indices.append(index)
        return indices

    def detect(  # تكشف الأجسام في إطار واحد
        self,
        frame: np.ndarray,
        *,
        conf: float,
        iou: float,
        class_names: list[str] | None,
        imgsz: int,
        prefer_gpu: bool = False,
    ) -> list[Detection]:
        """Detect objects on one BGR frame.

        ``class_names=None`` keeps every class the model knows. An empty list
        detects nothing. Confidence and IoU are clipped to a safe range.
        Calls are serialized because one shared YOLO model is not thread-safe.
        """
        if class_names is not None and len(class_names) == 0:
            return []
        image = coerce_bgr_uint8(frame)
        with self._lock:
            self._load_unlocked()
            indices = self._indices(class_names)
            if class_names is not None and not indices:
                return []
            allowed_ids = None if indices is None else set(indices)
            device = resolve_device(prefer_gpu)
            self.last_device = "cuda" if device == "0" else "cpu"
            kwargs = {
                "conf": float(np.clip(conf, 0.01, 0.99)),
                "iou": float(np.clip(iou, 0.05, 0.95)),
                "imgsz": int(imgsz),
                "device": device,
                "verbose": False,
            }
            if indices is not None:
                # These are ids in model.names, not positions in the selected-name list.
                kwargs["classes"] = list(indices)
            results = self._model.predict(image, **kwargs)
            if not results:
                return []
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return []
            xyxy = _as_numpy(boxes.xyxy)
            scores = _as_numpy(boxes.conf)
            classes = _as_numpy(boxes.cls)
            detections: list[Detection] = []
            requested = None if class_names is None else {str(name).strip().casefold() for name in class_names}
            for box, score, class_id in zip(xyxy, scores, classes):
                cid = int(class_id)
                if allowed_ids is not None and cid not in allowed_ids:
                    # A filter index (0 = first selected name) must not be read as a COCO id.
                    continue
                name = self.class_name(cid)
                if requested is not None and name.strip().casefold() not in requested:
                    continue
                detections.append(
                    Detection(
                        xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(score),
                        class_id=cid,
                        class_name=name,
                    )
                )
            return detections


def get_detector(model_path: str) -> ObjectDetector:  # ترجع كاشفاً واحداً مشتركاً حتى لا يُعاد تحميل النموذج
    """Return a process-wide detector so Streamlit reruns do not reload weights."""
    key = str(resolve_model_path(model_path))
    with _REGISTRY_LOCK:
        detector = _DETECTORS.get(key)
        if detector is None:
            detector = ObjectDetector(key)
            _DETECTORS[key] = detector
        return detector
