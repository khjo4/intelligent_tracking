"""Motion settings and the measurements produced by tracking."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import arabic_name, direction_label
from ui.charts import direction_chart
from ui.jobs import get_job
from ui.metrics_view import render_metrics
from ui.session_media import render_session_bar
from ui.settings_panel import render_motion_settings
from ui.theme import page_header


def _direction_table(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["class_name_ar"] = frame["class_name"].map(arabic_name)
    frame["direction_ar"] = frame["direction"].map(direction_label)
    columns = {
        "track_id": "المسار",
        "class_name_ar": "الفئة",
        "direction_ar": "الاتجاه العام",
        "speed_px_s": "بكسل/ثانية",
        "speed_kmh_est": "كم/س تقديري",
        "points": "نقاط المسار",
    }
    return frame.rename(columns=columns)[list(columns.values())]


def render() -> None:
    page_header("تحليل الحركة", "خط العد واتجاه المسار والخريطة الحرارية")
    render_session_bar(need_result=True)
    st.caption("اضبط خط العد هنا، ثم أعد تشغيل التحليل من الفيديو أو الكاميرا لتطبيق الإعدادات على جلسة جديدة.")
    render_motion_settings()
    job = get_job()
    live = job is not None and job.processed > 0
    result = job.live_stats() if live else st.session_state.get("result")
    if not result or not result.get("has_analysis"):
        st.info("شغّل التحليل أولاً من صفحة الفيديو أو الكاميرا، ثم ارجع هنا لقراءة المسارات والعبور.")
        return
    render_metrics(result)
    chart = direction_chart(result)
    if chart is not None:
        st.plotly_chart(chart, use_container_width=True)
    else:
        st.caption("لا توجد مسارات بعد لحساب اتجاه الحركة.")

    heatmap = result.get("heatmap_png")
    if heatmap:
        st.image(heatmap, caption="مناطق المرور الأكثر تكراراً", use_container_width=True)
    elif job is not None and job.pipeline is not None and job.last_original is not None and job.pipeline.heatmap.total:
        from ui.metrics_view import bgr_to_rgb

        overlay = job.pipeline.heatmap.overlay(job.last_original)
        st.image(bgr_to_rgb(overlay), caption="خريطة حرارية أولية", use_container_width=True)

    tracks = result.get("tracks") or []
    st.subheader("المسارات")
    if tracks:
        st.dataframe(_direction_table(tracks), use_container_width=True, hide_index=True)
    else:
        st.caption("لم يُسند رقم تتبع بعد.")

    events = result.get("crossing_events") or []
    st.subheader("أحداث عبور الخط")
    if events:
        table = pd.DataFrame(events)
        table["الفئة"] = table["class_name"].map(arabic_name)
        table["الاتجاه"] = table["direction"].map(direction_label)
        st.dataframe(
            table[["frame", "track_id", "الفئة", "الاتجاه"]].rename(
                columns={"frame": "الإطار", "track_id": "المسار"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"عدد العبور: {int(result.get('crossing_total') or 0)}")
    else:
        st.caption("لا يوجد عبور مسجّل. تأكد من أن الخط يقطع مسار الأجسام.")
