"""One-click analysis presets. Values stay on the existing widget ranges."""

from __future__ import annotations

from pathlib import Path

from config import MODELS_DIR
from modules.detector import coerce_model_path, model_choices
from ui.widget_state import push_widgets

# Logical setting field -> Streamlit widget key already used by the settings panel.
PRESET_WIDGET_KEYS: dict[str, str] = {
    "model_path": "set_model_path",
    "conf": "set_conf",
    "imgsz": "set_imgsz",
    "frame_stride": "set_stride",
    "chunk_size": "set_chunk",
}

PRESETS: tuple[dict, ...] = (
    {
        "id": "fast",
        "label": "سريع",
        "help": "يتخطى بعض الإطارات وقد يفوّت الأجسام الصغيرة.",
        "values": {
            "model_path": "yolo11n.pt",
            "conf": 0.40,
            "imgsz": 480,
            "frame_stride": 2,
            "chunk_size": 5,
        },
    },
    {
        "id": "balanced",
        "label": "متوازن",
        "help": "الإعداد الافتراضي: yolo11n بحجم 640 ومن دون تخطي إطارات.",
        "values": {
            "model_path": "yolo11n.pt",
            "conf": 0.35,
            "imgsz": 640,
            "frame_stride": 1,
            "chunk_size": 3,
        },
    },
    {
        "id": "accurate",
        "label": "دقة عالية",
        "help": "نموذج أكبر وعتبة أقل، مع معالجة كل إطار.",
        "values": {
            "model_path": "yolo11s.pt",
            "conf": 0.25,
            "imgsz": 640,
            "frame_stride": 1,
            "chunk_size": 2,
        },
    },
)


def preset_by_id(preset_id: str) -> dict:
    """Return one preset definition."""
    for preset in PRESETS:
        if preset["id"] == preset_id:
            return preset
    raise KeyError(preset_id)


def resolved_values(preset_id: str) -> dict:
    """Preset fields with the model path coerced onto the YOLO11 allowlist."""
    raw = preset_by_id(preset_id)["values"]
    model = coerce_model_path(raw["model_path"])
    if model not in model_choices():
        model = model_choices()[0]
    return {
        "model_path": model,
        "conf": float(raw["conf"]),
        "imgsz": int(raw["imgsz"]),
        "frame_stride": int(raw["frame_stride"]),
        "chunk_size": int(raw["chunk_size"]),
    }


def widget_updates(preset_id: str) -> dict[str, object]:
    """Session keys the settings widgets read."""
    values = resolved_values(preset_id)
    return {PRESET_WIDGET_KEYS[field]: values[field] for field in PRESET_WIDGET_KEYS}


def apply_preset(settings: dict, preset_id: str) -> dict:
    """Return a copy of ``settings`` with this preset's fields replaced."""
    updated = dict(settings)
    classes = updated.get("classes")
    if isinstance(classes, list):
        updated["classes"] = list(classes)
    updated.update(resolved_values(preset_id))
    return updated


def write_preset(state: dict, preset_id: str) -> dict:
    """Store a preset and refresh every widget key from the durable settings.

    Writing only the preset keys leaves the class list and the checkboxes to
    Streamlit's page cleanup, which remounts them empty and unchecked.
    """
    updated = apply_preset(dict(state.get("settings") or {}), preset_id)
    state["settings"] = updated
    push_widgets(state, updated)
    return updated


def model_weight_ready(path: str) -> bool:
    """True when the weight file is present and not empty."""
    file = MODELS_DIR / Path(str(path)).name
    try:
        return file.is_file() and file.stat().st_size > 0
    except OSError:
        return False


def unavailable_preset_message(preset_id: str) -> str | None:
    """Arabic warning when this preset's weight file is not in ``models/``."""
    preset = preset_by_id(preset_id)
    name = Path(str(preset["values"]["model_path"])).name
    if model_weight_ready(name):
        return None
    return (
        f"ملف {name} غير موجود في مجلد models. "
        f"وضع «{preset['label']}» يبقى على هذا النموذج ولن يُستبدل بنموذج آخر."
    )


def _same_value(field: str, current: object, expected: object) -> bool:
    if field == "model_path":
        return Path(str(current or "")).name == Path(str(expected)).name
    if isinstance(expected, float):
        try:
            return abs(float(current) - expected) < 1e-6
        except (TypeError, ValueError):
            return False
    return current == expected


def preset_view(state: dict) -> dict:
    """Preset fields currently shown by the widgets, or stored in settings."""
    settings = dict(state.get("settings") or {})
    for field, key in PRESET_WIDGET_KEYS.items():
        if key in state:
            settings[field] = state[key]
    return settings


def matching_preset_id(settings: dict) -> str | None:
    """Return the preset id whose fields match ``settings``, if one does."""
    for preset in PRESETS:
        expected = resolved_values(preset["id"])
        if all(_same_value(field, settings.get(field), value) for field, value in expected.items()):
            return preset["id"]
    return None


def presets_locked(job: object | None) -> bool:
    """Presets stay off while the current job is running or paused."""
    return job is not None and getattr(job, "status", None) in {"running", "paused"}
