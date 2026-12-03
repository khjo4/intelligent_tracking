"""Exports and charts for the current measured session."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import arabic_name, direction_label
from modules.errors import ExportError
from modules.report_generator import generate_pdf_report
from ui.charts import class_bar, class_pie, direction_chart, timeline_chart
from ui.downloads import download_button, existing_file
from ui.metrics_view import render_details, render_metrics
from ui.session_media import render_session_bar
from ui.theme import page_header


def preview_detections_frame(path: str | Path, nrows: int = 300):
    """Load only the first rows of a detections CSV."""
    return pd.read_csv(path, encoding="utf-8-sig", nrows=int(nrows))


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


def _render_tracks(result: dict) -> None:
    tracks = result.get("tracks") or []
    events = result.get("crossing_events") or []
    if not tracks and not events:
        return
    with st.expander("المسارات وعبور الخط", expanded=False):
        if tracks:
            st.dataframe(_direction_table(tracks), use_container_width=True, hide_index=True)
        else:
            st.caption("لم يُسند رقم تتبع بعد.")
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
            st.caption("لا يوجد عبور مسجّل.")


def _render_media(result: dict) -> None:
    heatmap = existing_file(result.get("heatmap_png"))
    if heatmap is not None:
        st.image(str(heatmap), caption="الخريطة الحرارية", use_container_width=True)
    snapshot = existing_file(result.get("snapshot"))
    if snapshot is not None:
        st.image(str(snapshot), caption="لقطة الإطار المعالج", use_container_width=True)

    st.subheader("التنزيل")
    video = existing_file(result.get("output_video"))
    if video is not None and video.suffix.lower() == ".mp4":
        st.video(str(video))
    if result.get("output_video"):
        download_button(result["output_video"], "تنزيل الفيديو المعالج")
    detections = existing_file(result.get("detections_csv"))
    if result.get("detections_csv"):
        download_button(result["detections_csv"], "تنزيل اكتشافات CSV")
    if detections is not None:
        try:
            preview_rows = 300
            frame = preview_detections_frame(detections, preview_rows)
            if len(frame) >= preview_rows:
                st.caption(f"عرض أول {preview_rows} صف من ملف الاكتشافات")
            else:
                st.caption(f"صفوف الاكتشافات المحفوظة: {len(frame)}")
            st.dataframe(frame, use_container_width=True, hide_index=True)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"تعذر عرض جدول الاكتشافات: {exc}")
    if result.get("counts_csv"):
        download_button(result["counts_csv"], "تنزيل إحصاءات العد CSV")


def render() -> None:
    page_header("التقارير", "نتائج الجلسة الحالية")
    render_session_bar(need_result=True)
    result = st.session_state.get("result")
    if not result or not result.get("has_analysis"):
        st.info("لا يوجد تحليل مكتمل. شغّل التحليل ثم ارجع هنا للتنزيل.")
        return
    render_metrics(result)
    render_details(result)
    charts = [class_bar(result), class_pie(result), timeline_chart(result), direction_chart(result)]
    shown = [chart for chart in charts if chart is not None]
    if not shown:
        st.caption("لا توجد فئات مكتشفة لرسم التوزيع.")
    for start in range(0, len(shown), 2):
        columns = st.columns(2)
        for column, chart in zip(columns, shown[start : start + 2]):
            column.plotly_chart(chart, use_container_width=True)
    _render_tracks(result)
    _render_media(result)

    if st.button("إنشاء تقرير PDF"):
        try:
            with st.spinner("جاري بناء المخططات والتقرير..."):
                report = generate_pdf_report(result)
            st.session_state.last_report = str(report)
            st.success(f"تم حفظ التقرير: {report.name}")
        except ExportError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"تعذر إنشاء PDF: {exc}")
    if st.session_state.get("last_report"):
        download_button(st.session_state.last_report, "تنزيل تقرير PDF")
