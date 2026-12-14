"""Exports and charts for the current measured session."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from config import (
    CSV_DIR,
    FRAMES_DIR,
    HEATMAPS_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    UPLOADS_DIR,
    VIDEOS_DIR,
    arabic_name,
    direction_label,
)
from modules.errors import ExportError
from modules.history_cleanup import clear_deleted_session, delete_history_entry
from modules.report_generator import generate_pdf_report
from ui.charts import class_bar, class_pie, direction_chart, timeline_chart
from ui.downloads import download_button, existing_file
from ui.metrics_view import render_details, render_metrics
from ui.session_media import render_session_bar
from ui.theme import page_header


# preview_detections_frame: بتقرأ أول صفوف من ملف الاكتشافات CSV بس
def preview_detections_frame(path: str | Path, nrows: int = 300):
    """Load only the first rows of a detections CSV."""
    return pd.read_csv(path, encoding="utf-8-sig", nrows=int(nrows))


# Important Arabic columns first so they stay visible; coordinates follow.
_PREVIEW_FIELDS = (
    ("class_name_ar", "الفئة"),
    ("direction_ar", "الاتجاه"),
    ("track_id", "المسار"),
    ("frame", "الإطار"),
    ("time_sec", "الزمن (ث)"),
    ("confidence", "الثقة"),
    ("speed_px_s", "بكسل/ث"),
    ("speed_kmh_est", "كم/س"),
    ("cx", "مركز س"),
    ("cy", "مركز ص"),
    ("x1", "x1"),
    ("y1", "y1"),
    ("x2", "x2"),
    ("y2", "y2"),
)


# _blank_cell: بتحط شرطة «—» بدل الخانات الفاضية
def _blank_cell(value):
    if value is None:
        return "—"
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text in {"", "None", "nan", "NaN", "<NA>"}:
        return "—"
    return value


# format_detections_preview: بتجهّز جدول الاكتشافات بعناوين عربية وترتيب مناسب
def format_detections_preview(frame: pd.DataFrame) -> pd.DataFrame:
    """Arabic headers, RTL column order, and an em dash instead of None."""
    table = frame.copy()
    # إذا ما في أعمدة عربية منترجم اسم الفئة والاتجاه
    if "class_name_ar" not in table.columns and "class_name" in table.columns:
        table["class_name_ar"] = table["class_name"].map(arabic_name)
    if "direction_ar" not in table.columns and "direction" in table.columns:
        table["direction_ar"] = table["direction"].map(direction_label)
    present = [(key, label) for key, label in _PREVIEW_FIELDS if key in table.columns]
    view = table[[key for key, _label in present]].copy()
    view.columns = [label for _key, label in present]
    return view.map(_blank_cell)


# list_saved_media: بتجيب الفيديوهات المعالجة من الأحدث، وبتربط كل فيديو بتقريره
def list_saved_media(
    videos_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> tuple[list[dict], list[Path]]:
    """Processed videos, newest first, each paired with a nearby PDF when one exists."""
    video_root = VIDEOS_DIR if videos_dir is None else videos_dir
    report_root = REPORTS_DIR if reports_dir is None else reports_dir
    videos: list[Path] = []
    reports: list[Path] = []
    if video_root.is_dir():
        videos = [
            path
            for path in video_root.iterdir()
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in {".mp4", ".avi", ".mov"}
        ]
    if report_root.is_dir():
        reports = [
            path
            for path in report_root.iterdir()
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() == ".pdf"
        ]
    videos.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    reports.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    used: set[Path] = set()
    items: list[dict] = []
    # منربط كل فيديو بأقرب تقرير PDF انعمل بعده بوقت قريب
    for video in videos:
        moment = video.stat().st_mtime
        match = None
        best = None
        for report in reports:
            if report in used:
                continue
            delta = report.stat().st_mtime - moment
            # التقرير لازم يكون من دقيقتين قبل الفيديو لنص ساعة بعده
            if -120 <= delta <= 1800 and (best is None or abs(delta) < best):
                best = abs(delta)
                match = report
        if match is not None:
            used.add(match)
        items.append({"video": video, "report": match, "mtime": moment})
    # التقارير اللي ما إلها فيديو
    orphans = [path for path in reports if path not in used]
    return items, orphans


# _direction_table: بتبني جدول المسارات بالفئة والاتجاه والسرعة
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


# _render_tracks: بتعرض جدول المسارات وجدول عبور الخط
def _render_tracks(result: dict) -> None:
    tracks = result.get("tracks") or []
    events = result.get("crossing_events") or []
    if not tracks and not events:
        return
    with st.expander("المسارات وعبور الخط", expanded=False):
        if tracks:
            st.dataframe(_direction_table(tracks), width='stretch', hide_index=True)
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
                width='stretch',
                hide_index=True,
            )
            st.caption(f"عدد العبور: {int(result.get('crossing_total') or 0)}")
        else:
            st.caption("لا يوجد عبور مسجّل.")


# _render_media: بتعرض الخريطة الحرارية واللقطة وأزرار التنزيل
def _render_media(result: dict) -> None:
    heatmap = existing_file(result.get("heatmap_png"))
    if heatmap is not None:
        st.image(str(heatmap), caption="الخريطة الحرارية", width='stretch')
    snapshot = existing_file(result.get("snapshot"))
    if snapshot is not None:
        st.image(str(snapshot), caption="لقطة الإطار المعالج", width='stretch')

    st.subheader("التنزيل")
    video = existing_file(result.get("output_video"))
    if video is not None and video.suffix.lower() == ".mp4":
        st.video(str(video))
    if result.get("output_video"):
        download_button(result["output_video"], "تنزيل الفيديو المعالج")
    detections = existing_file(result.get("detections_csv"))
    if result.get("detections_csv"):
        download_button(result["detections_csv"], "تنزيل اكتشافات CSV")
    # معاينة أول 300 صف من الاكتشافات
    if detections is not None:
        try:
            preview_rows = 300
            frame = preview_detections_frame(detections, preview_rows)
            if len(frame) >= preview_rows:
                st.caption(f"عرض أول {preview_rows} صف من ملف الاكتشافات")
            else:
                st.caption(f"صفوف الاكتشافات المحفوظة: {len(frame)}")
            st.caption("الأعمدة الأساسية أولاً. الملف المنزل يبقي أسماء الأعمدة الإنجليزية.")
            st.dataframe(format_detections_preview(frame), width='stretch', hide_index=True)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"تعذر عرض جدول الاكتشافات: {exc}")
    if result.get("counts_csv"):
        download_button(result["counts_csv"], "تنزيل إحصاءات العد CSV")


# _render_current: بتعرض نتائج الجلسة الحالية: الأرقام والرسوم والتنزيل
def _render_current(result: dict | None) -> None:
    if not result or not result.get("has_analysis"):
        st.info("لا يوجد تحليل مكتمل. شغّل التحليل ثم ارجع هنا للتنزيل.")
        return
    render_metrics(result)
    render_details(result)
    charts = [class_bar(result), class_pie(result), timeline_chart(result), direction_chart(result)]
    shown = [chart for chart in charts if chart is not None]
    if not shown:
        st.caption("لا توجد فئات مكتشفة لرسم التوزيع.")
    # منعرض الرسوم كل اتنين بصف
    for start in range(0, len(shown), 2):
        columns = st.columns(2)
        for column, chart in zip(columns, shown[start : start + 2]):
            column.plotly_chart(chart, width='stretch')
    _render_tracks(result)
    _render_media(result)

    # زر إنشاء تقرير PDF
    if st.button("إنشاء تقرير PDF"):
        try:
            with st.spinner("جاري بناء المخططات والتقرير..."):
                report = generate_pdf_report(result)
            st.session_state.last_report = str(report)
            st.success(f"تم حفظ التقرير: {report.name}")
        except ExportError as exc:
            st.error(str(exc))
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"تعذر إنشاء PDF: {exc}")
    if st.session_state.get("last_report"):
        download_button(st.session_state.last_report, "تنزيل تقرير PDF")


# _history_roots: المجلدات المسموح نحذف منها
def _history_roots() -> tuple[Path, ...]:
    return (UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR)


# _delete_history: بتحذف الفيديو وكل ملفاته وبتنظف الجلسة
def _delete_history(video: Path | None, report: Path | None) -> None:
    removed = delete_history_entry(
        video,
        report,
        videos_dir=VIDEOS_DIR,
        csv_dir=CSV_DIR,
        frames_dir=FRAMES_DIR,
        heatmaps_dir=HEATMAPS_DIR,
        reports_dir=REPORTS_DIR,
        uploads_dir=UPLOADS_DIR,
        roots=_history_roots(),
    )
    clear_deleted_session(st.session_state, removed)
    st.session_state.history_notice = "تم حذف الفيديو وملفاته."
    st.rerun()


# _confirm_delete: زر حذف مع رسالة تأكيد قبل الحذف
def _confirm_delete(token: str, video: Path | None, report: Path | None) -> None:
    with st.popover("حذف"):
        st.markdown(
            '<p dir="rtl">هل أنت متأكد من حذف هذا الفيديو؟ لا يمكن التراجع</p>',
            unsafe_allow_html=True,
        )
        if st.button("حذف", key=f"confirm_delete_{token}", type="primary"):
            _delete_history(video, report)


# _render_history: بتعرض سجل الفيديوهات والتقارير المحفوظة
def _render_history() -> None:
    notice = st.session_state.pop("history_notice", None)
    if notice:
        st.success(str(notice))
    items, orphans = list_saved_media()
    if not items and not orphans:
        st.info("لا توجد فيديوهات معالجة في مجلد المخرجات بعد.")
        return
    st.caption("الفيديوهات المعالجة، الأحدث أولاً، مع التقرير إن وُجد بجانبها.")
    for index, item in enumerate(items):
        video = item["video"]
        stamp = datetime.fromtimestamp(item["mtime"]).strftime("%Y-%m-%d %H:%M")
        with st.container(border=True):
            st.markdown(f'<p dir="rtl"><bdi dir="ltr">{html.escape(video.name)}</bdi> — {stamp}</p>', unsafe_allow_html=True)
            if video.suffix.lower() == ".mp4":
                st.video(str(video))
            download_button(video, "تنزيل الفيديو المعالج", key_prefix=f"hist_v_{index}")
            report = item.get("report")
            if report is not None:
                download_button(report, "تنزيل تقرير PDF", key_prefix=f"hist_r_{index}")
            else:
                st.caption("لا يوجد تقرير PDF مرتبط بهذا الفيديو.")
            _confirm_delete(video.stem, video, report)
    # التقارير اللي ما إلها فيديو مطابق
    if orphans:
        st.subheader("تقارير بلا فيديو مطابق")
        for index, report in enumerate(orphans):
            download_button(report, f"تنزيل {report.name}", key_prefix=f"hist_o_{index}")
            _confirm_delete(f"report_{report.stem}", None, report)


# render: الدالة الرئيسية لصفحة التقارير، فيها تبويبين: الجلسة الحالية والسجل
def render() -> None:
    page_header("التقارير", "نتائج الجلسة الحالية والسجل")
    render_session_bar(need_result=True)
    current_tab, history_tab = st.tabs(["الجلسة الحالية", "السجل"])
    with current_tab:
        _render_current(st.session_state.get("result"))
    with history_tab:
        _render_history()
