"""Landing page and analysis dashboard."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from config import REPORTS_DIR, VIDEOS_DIR
from modules.system_info import describe_compute_device
from ui.charts import class_bar, class_pie, direction_chart, timeline_chart
from ui.jobs import get_job
from ui.metrics_view import render_details, render_metrics
from ui.navigation import NAV_PAGES
from ui.session_media import has_analysis_result, render_session_bar

# A job is active while it is still running or paused. Finished jobs stay on
# the dashboard only when they have already processed frames.
_ACTIVE_STATUSES = frozenset({"running", "paused"})

LANDING_ACTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("تحليل فيديو", "ارفع مقطعاً وابدأ تتبع الأجسام", "video", "landing_video"),
    ("الكاميرا", "حلّل المشهد مباشرة من الكاميرا", "camera", "landing_camera"),
    ("تقنيات المعالجة", "استكشف الفلاتر والحركة والصورة", "dip", "landing_dip"),
    ("تحليل الحركة", "راجع المسارات والاتجاه وعبور الخط", "motion", "landing_motion"),
    ("التقارير", "اعرض التقارير والملفات المحفوظة", "reports", "landing_reports"),
    ("مقارنة الخوارزميات", "قارن الطرق التقليدية مع كشف YOLO", "compare", "landing_compare"),
)


def count_real_files(directory: Path) -> int:
    """Count saved files, skipping ``.gitkeep`` and other hidden names."""
    try:
        entries = list(Path(directory).iterdir())
    except (OSError, NotADirectoryError):
        return 0
    total = 0
    for path in entries:
        if path.name == ".gitkeep" or path.name.startswith("."):
            continue
        try:
            if path.is_file():
                total += 1
        except OSError:
            continue
    return total


def job_needs_dashboard(job: object | None) -> bool:
    """True when a job is active or has already processed frames."""
    if job is None:
        return False
    try:
        processed = int(getattr(job, "processed", 0) or 0)
    except (TypeError, ValueError):
        processed = 0
    if processed > 0:
        return True
    return getattr(job, "status", None) in _ACTIVE_STATUSES


def heatmap_on_disk(heatmap: object) -> bool:
    """True only when ``heatmap`` points at a file that is still on disk."""
    if not isinstance(heatmap, (str, Path)):
        return False
    try:
        return Path(heatmap).is_file()
    except (OSError, ValueError, TypeError):
        return False


def build_status_strip_html(
    *,
    model_name: str,
    weights_present: bool,
    device: str,
    device_note: str,
    videos: int,
    reports: int,
) -> str:
    """Return the RTL system-status strip. Values are escaped."""
    presence = "الأوزان موجودة" if weights_present else "الأوزان غير موجودة"
    presence_class = "is-ok" if weights_present else "is-missing"
    return (
        '<section class="home-status" dir="rtl" aria-label="حالة النظام">'
        '<div class="home-status-item"><span>النموذج</span>'
        f"<strong>{html.escape(model_name)}</strong>"
        f'<em class="{presence_class}">{presence}</em></div>'
        '<div class="home-status-item"><span>الجهاز</span>'
        f"<strong>{html.escape(device)}</strong>"
        f"<em>{html.escape(device_note)}</em></div>"
        '<div class="home-status-item"><span>المخرجات</span>'
        f"<strong>{int(videos)} فيديو · {int(reports)} تقرير</strong></div>"
        "</section>"
    )


def _selected_model() -> tuple[str, bool]:
    settings = st.session_state.get("settings") or {}
    raw = settings.get("model_path")
    if raw is None or not str(raw).strip():
        return "غير محدد", False
    path = Path(str(raw))
    try:
        present = path.is_file()
    except OSError:
        present = False
    return path.name or "غير محدد", present


def _render_status_strip() -> None:
    name, present = _selected_model()
    settings = st.session_state.get("settings") or {}
    device, note = describe_compute_device(prefer_gpu=bool(settings.get("prefer_gpu", False)))
    st.markdown(
        build_status_strip_html(
            model_name=name,
            weights_present=present,
            device=device,
            device_note=note,
            videos=count_real_files(VIDEOS_DIR),
            reports=count_real_files(REPORTS_DIR),
        ),
        unsafe_allow_html=True,
    )


def _render_landing() -> None:
    st.markdown(
        """
        <section class="landing-hero" dir="rtl">
          <div class="landing-copy">
            <div class="landing-eyebrow"><span class="landing-mark" aria-hidden="true"></span> رؤية حاسوبية ذكية · YOLO + ByteTrack</div>
            <h1>شاهد المشهد.<br><span>وافهم ما يحدث.</span></h1>
            <p class="landing-lead">من الفيديو إلى الرؤية الواضحة — اكشف الأجسام، تتبّع حركتها، وحوّل كل إطار إلى معلومة.</p>
            <div class="landing-points">
              <span><i>01</i> كشف ذكي للأجسام</span>
              <span><i>02</i> تتبّع مستمر للمسارات</span>
              <span><i>03</i> إحصاءات وتقارير جاهزة</span>
            </div>
          </div>
          <div class="landing-visual" aria-label="تصور بصري لتحليل وتتبع الأجسام">
            <div class="visual-topline"><span>تصوّر توضيحي</span><span class="visual-status">واجهة تحليل الأجسام</span></div>
            <div class="visual-scene">
              <svg class="scene-svg" viewBox="0 0 640 390" role="img" aria-label="مشهد طريق مع أجسام يجري تتبعها">
                <defs>
                  <linearGradient id="sceneSky" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stop-color="#132649"/>
                    <stop offset="1" stop-color="#091326"/>
                  </linearGradient>
                  <linearGradient id="sceneRoad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stop-color="#263a59"/>
                    <stop offset="1" stop-color="#111c30"/>
                  </linearGradient>
                </defs>
                <rect width="640" height="390" fill="url(#sceneSky)"/>
                <circle cx="500" cy="82" r="44" fill="#4c8dff" opacity=".12"/>
                <path d="M0 235 85 169 145 215 215 150 280 230 365 162 438 230 525 165 640 238V390H0Z" fill="#162844" opacity=".8"/>
                <path d="M226 196h190l164 194H62Z" fill="url(#sceneRoad)"/>
                <path d="m306 220-9 47h25l-5-47m-25 79-10 48h37l-4-48" fill="#7793b8" opacity=".65"/>
                <path d="M0 274h640M0 318h640M0 360h640" stroke="#304768" stroke-width="1" opacity=".55"/>
                <g fill="#a9c5e9" opacity=".9">
                  <circle cx="390" cy="210" r="9"/><path d="m383 222 15 1 7 39h-29Z"/>
                  <path d="m384 259-6 28h8l8-22 8 22h8l-5-28Z"/>
                  <path d="m384 232-15 17 5 5 15-12m8-10 13 16-5 5-15-12Z"/>
                </g>
                <g transform="translate(148 265)">
                  <path d="m4 30 9-21h96l22 21v29H4Z" fill="#4c8dff"/>
                  <path d="m23 12-6 17h82l-13-17Z" fill="#a9d8ff"/>
                  <circle cx="32" cy="59" r="11" fill="#091326" stroke="#9bc7ff" stroke-width="4"/>
                  <circle cx="107" cy="59" r="11" fill="#091326" stroke="#9bc7ff" stroke-width="4"/>
                </g>
              </svg>
              <div class="track-box track-person"><span>شخص</span></div>
              <div class="track-box track-car"><span>سيارة</span></div>
              <div class="track-sweep"></div>
              <div class="visual-readout"><span>مثال بصري لتتبّع المسارات</span></div>
            </div>
            <div class="visual-footer"><span>كشف الأجسام</span><span>تتبّع المسارات</span><span>رسم توضيحي</span></div>
          </div>
          <div class="hero-orbit orbit-one"></div><div class="hero-orbit orbit-two"></div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="landing-action-title" dir="rtl">ابدأ من هنا <span>اختر طريقة التحليل المناسبة لك</span></div>', unsafe_allow_html=True)
    with st.container(key="landing_actions"):
        for start in range(0, len(LANDING_ACTIONS), 3):
            columns = st.columns(3)
            for column, (title, caption, page_key, button_key) in zip(
                columns, LANDING_ACTIONS[start : start + 3]
            ):
                with column:
                    st.markdown(
                        f'<div class="landing-action-copy" dir="rtl"><b>{title}</b><span>{caption}</span></div>',
                        unsafe_allow_html=True,
                    )
                    if st.button("ابدأ الآن  ←", key=button_key, use_container_width=True):
                        page = NAV_PAGES.get(page_key)
                        if page is not None:
                            st.switch_page(page)

    st.markdown(
        """
        <section class="landing-capabilities" dir="rtl">
          <div class="capability-heading"><div><span class="landing-section-kicker">من الرؤية إلى القرار</span><h2>كل إطار يحكي قصة</h2></div>
            <p>أدوات مترابطة تمنحك صورة أوضح عن الأجسام وحركتها.</p>
          </div>
          <div class="capability-grid">
            <article class="capability-card"><div class="capability-icon">⌗</div><span class="capability-number">01 / DETECT</span><h3>اكتشاف دقيق</h3><p>تعرّف على الأشخاص والمركبات وأجسام أخرى باستخدام YOLO.</p></article>
            <article class="capability-card"><div class="capability-icon">↗</div><span class="capability-number">02 / TRACK</span><h3>تتبّع المسارات</h3><p>تابع حركة كل جسم بمعرّف ثابت عبر إطارات الفيديو.</p></article>
            <article class="capability-card"><div class="capability-icon">▥</div><span class="capability-number">03 / UNDERSTAND</span><h3>حلّل النتائج</h3><p>راجع الإحصاءات والاتجاهات والتقارير في مكان واحد.</p></article>
          </div>
          <div class="landing-bottom-line"><span>INTELLIGENT OBJECT TRACKING</span><span>رؤية أوضح. تحليل أذكى.</span></div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _processed_frames(job: object | None) -> int:
    if job is None:
        return 0
    try:
        return int(getattr(job, "processed", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _render_results(job: object | None) -> None:
    result = st.session_state.get("result")
    if job is not None and _processed_frames(job) > 0:
        st.markdown("### نتائج المعالجة الحالية")
        st.caption("نتائج أولية. أكمل المعالجة من صفحة الفيديو أو الكاميرا.", text_alignment="right")
        data = job.live_stats(include_history=False)
        render_metrics(data)
        render_details(data)
        return
    if job is not None and getattr(job, "status", None) in _ACTIVE_STATUSES:
        st.info("المعالجة تعمل الآن. ستظهر الأرقام هنا بعد أول إطار.")
    if result and result.get("has_analysis"):
        st.markdown("### آخر نتائج التحليل")
        render_metrics(result)
        render_details(result)
        charts = [
            class_bar(result),
            class_pie(result),
            timeline_chart(result),
            direction_chart(result),
        ]
        available = [chart for chart in charts if chart is not None]
        if not available:
            st.caption("لا توجد بيانات كافية للرسم.", text_alignment="right")
        else:
            for start in range(0, len(available), 2):
                columns = st.columns(2)
                for column, chart in zip(columns, available[start : start + 2]):
                    column.plotly_chart(chart, use_container_width=True)
        heatmap = result.get("heatmap_png")
        if heatmap_on_disk(heatmap):
            st.image(str(heatmap), caption="الخريطة الحرارية", use_container_width=True)


def _render_dashboard(job: object | None) -> None:
    with st.container(key="home_dashboard"):
        st.markdown(
            """
            <div class="home-dashboard-title" dir="rtl">
              <h2>لوحة النتائج</h2>
              <span>تظهر أولاً أثناء التحليل وبعد اكتماله</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if has_analysis_result():
            if st.button("فتح التقارير  ←", key="home_goto_reports"):
                page = NAV_PAGES.get("reports")
                if page is not None:
                    st.switch_page(page)
        _render_results(job)


def render() -> None:
    render_session_bar()
    _render_status_strip()
    job = get_job()
    if has_analysis_result() or job_needs_dashboard(job):
        _render_dashboard(job)
        with st.expander("نظرة عامة", expanded=False):
            _render_landing()
        return
    _render_landing()
