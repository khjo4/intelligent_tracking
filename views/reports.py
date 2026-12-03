"""Exports and charts for the current measured session."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from modules.errors import ExportError
from modules.report_generator import generate_pdf_report
from ui.charts import class_bar, class_pie, direction_chart, timeline_chart
from ui.downloads import download_file
from ui.metrics_view import render_details, render_metrics
from ui.session_media import render_session_bar
from ui.theme import page_header


def preview_detections_frame(path: str | Path, nrows: int = 300):
    """Load only the first rows of a detections CSV."""
    return pd.read_csv(path, encoding="utf-8-sig", nrows=int(nrows))


def _download(path: str, label: str) -> None:
    download_file(path, label)


def render() -> None:
    page_header("التقارير", "نتائج الجلسة الحالية")
    render_session_bar(need_result=True)
    result = st.session_state.get("result")
    if not result or not result.get("has_analysis"):
        st.info("لا يوجد تحليل مكتمل. شغّل فيديو أو كاميرا ثم ارجع هنا للتنزيل.")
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
    if result.get("heatmap_png"):
        st.image(result["heatmap_png"], caption="الخريطة الحرارية", use_container_width=True)
    if result.get("snapshot"):
        st.image(result["snapshot"], caption="لقطة الإطار المعالج", use_container_width=True)

    st.subheader("التنزيل")
    if result.get("output_video"):
        video_path = Path(result["output_video"])
        if video_path.suffix.lower() == ".mp4" and video_path.is_file():
            st.video(str(video_path))
        _download(result["output_video"], "تنزيل الفيديو المعالج")
    if result.get("detections_csv"):
        _download(result["detections_csv"], "تنزيل اكتشافات CSV")
        try:
            preview_rows = 300
            detections = preview_detections_frame(result["detections_csv"], preview_rows)
            if len(detections) >= preview_rows:
                st.caption(f"عرض أول {preview_rows} صف من ملف الاكتشافات")
            else:
                st.caption(f"صفوف الاكتشافات المحفوظة: {len(detections)}")
            st.dataframe(detections, use_container_width=True, hide_index=True)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"تعذر عرض جدول الاكتشافات: {exc}")
    if result.get("counts_csv"):
        _download(result["counts_csv"], "تنزيل إحصاءات العد CSV")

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
        _download(st.session_state.last_report, "تنزيل تقرير PDF")
