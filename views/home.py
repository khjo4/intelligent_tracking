"""Landing page: status, a short result summary, and project notes."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from modules.analytics import primary_metrics
from modules.detector import coerce_model_path
from modules.system_info import collect_runtime_info, probe_compute_status, storage_counts
from ui.jobs import get_job
from ui.navigation import NAV_PAGES

# أسماء الأرقام اللي منعرضها بملخص الصفحة الرئيسية
_SUMMARY_LABELS = (
    "إجمالي الاكتشافات",
    "المسارات الفريدة",
    "الأشخاص",
    "المركبات",
    "عبور الخط",
)


# _render_landing: بتعرض واجهة الترحيب مع الرسمة وأزرار البداية
def _render_landing() -> None:
    # قسم الترحيب مكتوب HTML مع رسمة SVG توضيحية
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

    # الأزرار التلاتة: التحليل والتقارير ومختبر المعالجة
    st.markdown('<div class="landing-action-title" dir="rtl">ابدأ من هنا <span>اختر طريقة التحليل المناسبة لك</span></div>', unsafe_allow_html=True)
    with st.container(key="landing_actions"):
        columns = st.columns(3)
        actions = [
            (columns[0], "التحليل", "فيديو أو كاميرا مباشرة", "analysis", "home_analysis"),
            (columns[1], "التقارير", "الرسوم والتنزيل والتقرير الكامل", "reports", "home_reports"),
            (columns[2], "مختبر المعالجة", "المرشحات ومقارنة الخوارزميات", "lab", "home_lab"),
        ]
        for column, title, caption, page_key, button_key in actions:
            with column:
                st.markdown(
                    f'<div class="landing-action-copy" dir="rtl"><b>{title}</b><span>{caption}</span></div>',
                    unsafe_allow_html=True,
                )
                if st.button("ابدأ الآن  ←", key=button_key, width='stretch'):
                    _open_page(page_key)


# _open_page: بتنقلنا لصفحة تانية حسب اسمها
def _open_page(page_key: str) -> None:
    page = NAV_PAGES.get(page_key)
    if page is not None:
        st.switch_page(page)


# _status_cell: بتبني خانة وحدة بشريط الحالة
def _status_cell(label: str, value: str, note: str = "", *, missing: bool = False) -> str:
    note_html = ""
    if note:
        css = "missing" if missing else ""
        # html.escape لحماية النص قبل ما نحطه بالـ HTML
        note_html = f'<em class="{css}">{html.escape(note)}</em>'
    return (
        "<article>"
        f"<span>{html.escape(label)}</span>"
        f"<strong>{html.escape(value)}</strong>"
        f"{note_html}"
        "</article>"
    )


# _render_status_strip: بتعرض شريط الحالة: النموذج والجهاز وعدد الفيديوهات والتقارير
def _render_status_strip() -> None:
    settings = st.session_state.get("settings") or {}
    model = Path(coerce_model_path(settings.get("model_path")))
    # منتأكد إنو ملف أوزان النموذج موجود
    weights_ok = model.is_file()
    compute = probe_compute_status()
    counts = storage_counts()
    cells = "".join(
        (
            _status_cell(
                "النموذج",
                model.name,
                "الأوزان موجودة" if weights_ok else "الأوزان غير موجودة محلياً",
                missing=not weights_ok,
            ),
            _status_cell("الجهاز", compute["label"], compute["detail"]),
            _status_cell("فيديوهات محفوظة", str(counts["videos"])),
            _status_cell("تقارير محفوظة", str(counts["reports"])),
        )
    )
    st.markdown(f'<section class="status-strip" dir="rtl">{cells}</section>', unsafe_allow_html=True)


# _summary_items: بتختار من النتائج بس الأرقام الأساسية
def _summary_items(data: dict) -> list[tuple[str, str]]:
    wanted = set(_SUMMARY_LABELS)
    return [item for item in primary_metrics(data) if item[0] in wanted]


# _render_summary: بتعرض ملخص أرقام المعالجة الحالية أو آخر تحليل
def _render_summary() -> None:
    """Key figures only. Charts and the heatmap stay on the reports page."""
    job = get_job()
    result = st.session_state.get("result")
    completed = bool(result and result.get("has_analysis"))
    # إذا ما في معالجة ولا تحليل خالص، ما منعرض شي
    if job is None and not completed:
        return
    data = None
    # إذا في معالجة شغّالة منعرض أرقامها المباشرة، وإلا منعرض آخر نتيجة
    if job is not None and int(getattr(job, "processed", 0) or 0) > 0:
        data = job.live_stats(include_history=False)
        title = "ملخص المعالجة الحالية"
    elif completed:
        data = result
        title = "ملخص آخر تحليل"
    else:
        title = "معالجة جارية"
    with st.container(border=True):
        st.markdown(f"### {title}")
        st.caption("الأرقام الأساسية فقط. الرسوم والخريطة الحرارية في صفحة التقارير.")
        if data:
            items = _summary_items(data)
            columns = st.columns(len(items) or 1)
            for column, (label, value) in zip(columns, items):
                column.metric(label, value)
        else:
            st.caption("بدأت المعالجة ولم تُحفظ أرقام بعد.")
        if st.button("عرض التقرير الكامل", key="home_full_report", width='stretch'):
            _open_page("reports")


# _render_about: بتعرض تعريف المشروع والمراجع وإصدارات المكتبات
def _render_about() -> None:
    st.markdown(
        '<div class="landing-action-title" dir="rtl">حول المشروع <span>تعريف مختصر</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            """
            <div class="rtl-block" dir="rtl">
                <p>
                    يكشف المشروع الأجسام في الفيديو باستخدام YOLO، ويتتبعها باستخدام ByteTrack،
                    ويعرض طرق المعالجة التقليدية: المرشحات، العمليات الشكلية، طرح الخلفية،
                    التدفق البصري، والمحيطات.
                </p>
                <p><b>المراجع.</b></p>
                <ul class="ref-list">
                  <li><bdi dir="ltr">Lucas and Kanade (1981)</bdi></li>
                  <li><bdi dir="ltr">Zivkovic (2004)</bdi></li>
                  <li><bdi dir="ltr">Farnebäck (2003)</bdi></li>
                  <li><bdi dir="ltr">Zhang et al. (2022) — ByteTrack</bdi></li>
                  <li><bdi dir="ltr">Ultralytics YOLO11 — COCO</bdi></li>
                </ul>
                <p>التشغيل الافتراضي على المعالج. سرعة كم/س تقدير وتحتاج قيمة متر لكل بكسل. نصوص المربعات داخل الإطار بالإنجليزية.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("إصدارات المكتبات", expanded=False):
            st.dataframe(
                [{"المكتبة": name, "الإصدار": version} for name, version in collect_runtime_info().items()],
                width='stretch',
                hide_index=True,
            )


# render: الدالة الرئيسية، بترتب أقسام الصفحة
def render() -> None:
    _render_summary()
    _render_status_strip()
    _render_landing()
    _render_about()
