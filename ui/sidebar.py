"""Sidebar presets and the compact session card."""

from __future__ import annotations

import html

import streamlit as st

from ui.jobs import get_job
from ui.presets import (
    PRESETS,
    matching_preset_id,
    preset_view,
    presets_locked,
    unavailable_preset_message,
    write_preset,
)
from ui.runner import finalize_job
from ui.session_card import summarize_session


def _apply_preset(preset_id: str) -> None:
    write_preset(st.session_state, preset_id)


def render_presets(locked: bool) -> None:
    """Three preset buttons. They follow the same lock as a running job."""
    st.markdown(
        '<div class="side-kicker" dir="rtl">أوضاع جاهزة</div>',
        unsafe_allow_html=True,
    )
    active = matching_preset_id(preset_view(st.session_state))
    columns = st.columns(3)
    for column, preset in zip(columns, PRESETS):
        column.button(
            preset["label"],
            key=f"preset_{preset['id']}",
            help=preset["help"],
            type="primary" if active == preset["id"] else "secondary",
            disabled=locked,
            use_container_width=True,
            on_click=_apply_preset,
            args=(preset["id"],),
        )
    if locked:
        st.caption("الأوضاع مقفلة أثناء هذه المهمة.")


def _summary_for(job) -> dict:
    result = st.session_state.get("result")
    if not isinstance(result, dict):
        result = {}
    if job is not None:
        stats = job.live_stats(include_history=False)
        source = getattr(job, "source_name", None) or stats.get("source_name")
        return summarize_session(
            job_status=getattr(job, "status", None),
            source_name=source,
            has_analysis=bool(stats.get("has_analysis")),
            unique_tracks=stats.get("unique_tracks"),
            total_detections=stats.get("total_detections"),
            fps=stats.get("avg_processing_fps"),
            processed_frames=stats.get("processed_frames"),
        )
    source = result.get("source_name") or st.session_state.get("video_label") or st.session_state.get("video_path")
    return summarize_session(
        source_name=source,
        has_analysis=bool(result.get("has_analysis")),
        result_error=st.session_state.get("result_error"),
        unique_tracks=result.get("unique_tracks"),
        total_detections=result.get("total_detections"),
        fps=result.get("avg_processing_fps"),
        processed_frames=result.get("processed_frames"),
    )


def _card_html(summary: dict) -> str:
    source = summary.get("source")
    source_html = (
        f'<p class="side-source"><bdi dir="ltr">{html.escape(source)}</bdi></p>' if source else ""
    )
    metrics = summary.get("metrics") or ()
    metric_html = ""
    if metrics:
        cells = "".join(
            f"<div><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>"
            for label, value in metrics
        )
        metric_html = f'<div class="side-metrics count-{len(metrics)}">{cells}</div>'
    kind = html.escape(str(summary.get("kind") or "ready"))
    badge = html.escape(str(summary.get("badge") or ""))
    return (
        f'<section class="side-card" dir="rtl">'
        f'<header><span>حالة الجلسة</span><em class="side-badge {kind}">{badge}</em></header>'
        f"{source_html}{metric_html}</section>"
    )


def render_session_card(job) -> None:
    """Status badge, source name, and up to two figures."""
    st.markdown(_card_html(_summary_for(job)), unsafe_allow_html=True)


def render_sidebar(*, show_presets: bool = True) -> None:
    """Title, session card, and — on the analysis page — the presets."""
    job = get_job()
    locked = presets_locked(job)
    st.markdown("### نظام ذكي لكشف وتتبع الأجسام")
    if show_presets:
        render_presets(locked)
        missing = unavailable_preset_message("accurate")
        if missing:
            st.warning(missing)
    render_session_card(job)
    if locked and st.button("إيقاف", key="sidebar_stop"):
        finalize_job(job)
        st.success("تم الإيقاف")
        st.rerun()
