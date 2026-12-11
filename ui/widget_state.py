"""Durable analysis settings and the widget keys that display them.

Streamlit drops widget values when a page unmounts (``persist_state`` is off
by default). A preset click writes only some of those keys, so the next visit
remounts the others at the element default: an empty class list and unchecked
boxes. The settings dict is not a widget, so it survives. This module copies
widget edits into that dict only while the analysis widgets are on screen,
then writes the dict back onto the keys before the widgets mount.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from modules.detector import coerce_model_path

# Set at the end of a run that actually built the analysis widgets.
WIDGETS_SHOWN = "_analysis_widgets_shown"

Cast = Callable[[Any], Any]


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _classes(value: Any) -> list:
    if not value:
        return []
    return [str(item) for item in list(value)]


# Widget key, settings field, caster. Order matches the settings panel.
BINDINGS: tuple[tuple[str, str, Cast], ...] = (
    ("set_model_path", "model_path", lambda value: coerce_model_path(value)),
    ("set_conf", "conf", float),
    ("set_iou", "iou", float),
    ("set_imgsz", "imgsz", int),
    ("set_classes", "classes", _classes),
    ("set_all_classes", "all_classes", bool),
    ("set_prefer_gpu", "prefer_gpu", bool),
    ("set_show_trajectories", "show_trajectories", bool),
    ("set_show_ids", "show_ids", bool),
    ("set_show_conf", "show_conf", bool),
    ("set_show_heatmap", "show_heatmap", bool),
    ("set_show_bg", "show_bg", bool),
    ("set_bg_method", "bg_method", _text),
    ("set_bg_history", "bg_history", int),
    ("set_bg_var", "bg_var_threshold", float),
    ("set_shadows", "detect_shadows", bool),
    ("set_show_contours", "show_contours", bool),
    ("set_min_area", "min_contour_area", int),
    ("set_morph", "morph_op", _text),
    ("set_morph_k", "morph_ksize", int),
    ("set_mask_th", "mask_threshold", int),
    ("set_filter", "filter_name", _text),
    ("set_filter_before", "filter_before_detect", bool),
    ("set_preview_filter", "preview_filter", bool),
    ("set_gauss_k", "gaussian_ksize", int),
    ("set_gauss_s", "gaussian_sigma", float),
    ("set_median_k", "median_ksize", int),
    ("set_bi_d", "bilateral_d", int),
    ("set_bi_c", "bilateral_sigma_color", float),
    ("set_bi_s", "bilateral_sigma_space", float),
    ("set_show_flow", "show_flow", bool),
    ("set_flow_method", "flow_method", _text),
    ("set_line_enabled", "line_enabled", bool),
    ("set_line_x1", "line_x1", float),
    ("set_line_y1", "line_y1", float),
    ("set_line_x2", "line_x2", float),
    ("set_line_y2", "line_y2", float),
    ("set_speed", "speed_enabled", bool),
    ("set_mpp", "meters_per_pixel", float),
    ("set_stride", "frame_stride", int),
    ("set_lost", "lost_track_buffer", int),
    ("set_chunk", "chunk_size", int),
)


def capture_widgets(state: dict, settings: dict) -> None:
    """Copy widget keys that are present into ``settings``. Missing keys are kept."""
    for key, field, cast in BINDINGS:
        if key not in state:
            continue
        settings[field] = cast(state[key])
    if isinstance(settings.get("classes"), list):
        settings["classes"] = list(settings["classes"])


def push_widgets(state: dict, settings: dict) -> None:
    """Write every widget key from ``settings`` so a remount cannot use the element default."""
    for key, field, cast in BINDINGS:
        state[key] = cast(settings.get(field))


def reconcile_widget_state(state: dict) -> None:
    """Pull on-screen edits, then seed every widget key from the durable dict.

    The shown-flag is true only after the analysis widgets were built. A later
    page therefore does not copy Streamlit's empty defaults back into settings.
    """
    settings = state.get("settings")
    if not isinstance(settings, dict):
        return
    if state.get(WIDGETS_SHOWN):
        capture_widgets(state, settings)
    settings["model_path"] = coerce_model_path(settings.get("model_path"))
    push_widgets(state, settings)
    state[WIDGETS_SHOWN] = False


def mark_widgets_shown(state: dict) -> None:
    """Call after the analysis widgets have been created and synced."""
    state[WIDGETS_SHOWN] = True
