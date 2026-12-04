"""Aggregate measured session values for the dashboard and exports."""

from __future__ import annotations

from modules.formatting import format_count, format_duration, format_fps


def primary_metrics(result: dict) -> list[tuple[str, str]]:
    """Return the ten dashboard metrics in display order.

    Labels are Arabic. Values are formatted from the session dictionary and are
    never replaced with sample data.
    """
    return [
        ("إجمالي الاكتشافات", format_count(result.get("total_detections"))),
        ("المسارات الفريدة", format_count(result.get("unique_tracks"))),
        ("الأشخاص", format_count(result.get("people"))),
        ("المركبات", format_count(result.get("vehicles"))),
        ("السيارات", format_count(result.get("cars"))),
        ("الدراجات النارية", format_count(result.get("motorcycles"))),
        ("الحافلات والشاحنات", format_count(result.get("buses_trucks"))),
        ("عبور الخط", format_count(result.get("crossing_total"))),
        ("سرعة المعالجة مع العرض", format_fps(result.get("avg_processing_fps"))),
        ("مدة المعالجة", format_duration(result.get("processing_time_sec"))),
    ]


def has_measured_results(result: dict | None) -> bool:
    """True only when at least one frame was actually processed."""
    return bool(result) and int(result.get("processed_frames") or 0) > 0
