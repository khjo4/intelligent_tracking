"""YOLO object detection wrapper. Inference defaults to the CPU."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from modules.datatypes import Detection
from modules.errors import ModelLoadError

logger = logging.getLogger(__name__)
_DETECTORS: dict[str, "ObjectDetector"] = {}


def resolve_device(prefer_gpu: bool) -> str:
    """Use CUDA only when the user asks for it and a GPU is actually available."""
    if prefer_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
        except Exception:
            logger.info("CUDA was requested but PyTorch CUDA is not available")
    return "cpu"


class ObjectDetector:
    """Lazy-loaded Ultralytics YOLO detector."""

    def __init__(self, model_path: str) -> None:
        self.model_path = str(model_path or "yolo11n.pt")
        self._model = None
        self.last_device = "cpu"

    @property
    def model(self):
        self.load()
        return self._model

    def load(self):
        """Load weights, downloading an official checkpoint on first use."""
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - depends on the environment
            raise ModelLoadError(
                "تعذر استيراد Ultralytics. ثبّت المتطلبات ثم أعد تشغيل التطبيق."
            ) from exc
        try:
            self._model = self._load_yolo(YOLO)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                "تعذر تحميل نموذج YOLO. تحقق من المسار، ومن اتصال الإنترنت عند أول تنزيل للأوزان. "
                f"التفاصيل: {exc}"
            ) from exc
        return self._model

    def _load_yolo(self, yolo_cls):
        path = Path(self.model_path)
        if path.is_file() and path.stat().st_size > 0:
            return yolo_cls(str(path))
        # A bare official name such as yolo11n.pt is downloaded by Ultralytics.
        model = yolo_cls(path.name)
        downloaded = getattr(model, "ckpt_path", None)
        if path.parent != Path(".") and downloaded:
            source = Path(str(downloaded))
            if source.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.is_file():
                    shutil.copy(source, path)
                    return yolo_cls(str(path))
        return model

    def class_name(self, class_id: int | None) -> str:
        """Resolve a class index through the loaded model names."""
        if class_id is None or self._model is None:
            return "unknown"
        names = self._model.names
        index = int(class_id)
        if isinstance(names, dict):
            return str(names.get(index, index))
        if 0 <= index < len(names):
            return str(names[index])
        return str(index)

    def _indices(self, class_names: list[str] | None) -> list[int] | None:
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

    def detect(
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
        """
        if class_names is not None and len(class_names) == 0:
            return []
        self.load()
        indices = self._indices(class_names)
        if class_names is not None and not indices:
            return []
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
            kwargs["classes"] = indices
        results = self._model.predict(frame, **kwargs)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        detections: list[Detection] = []
        for box, score, class_id in zip(xyxy, scores, classes):
            name = self.class_name(int(class_id))
            detections.append(
                Detection(
                    xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(score),
                    class_id=int(class_id),
                    class_name=name,
                )
            )
        return detections


def get_detector(model_path: str) -> ObjectDetector:
    """Return a process-wide detector so Streamlit reruns do not reload weights."""
    key = str(model_path or "yolo11n.pt")
    detector = _DETECTORS.get(key)
    if detector is None:
        detector = ObjectDetector(key)
        _DETECTORS[key] = detector
    return detector
