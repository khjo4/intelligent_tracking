"""Landing page and analysis dashboard."""

from __future__ import annotations

import streamlit as st

from ui.charts import class_bar, class_pie, direction_chart, timeline_chart
from ui.jobs import get_job
from ui.metrics_view import render_details, render_metrics
from ui.navigation import NAV_PAGES
from ui.session_media import has_analysis_result, render_session_bar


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
        columns = st.columns(3)
        actions = [
            (columns[0], "تحليل فيديو", "ارفع مقطعاً وابدأ تتبع الأجسام", "video", "landing_video"),
            (columns[1], "الكاميرا", "حلّل المشهد مباشرة من الكاميرا", "camera", "landing_camera"),
            (columns[2], "تقنيات المعالجة", "استكشف الفلاتر والحركة والصورة", "dip", "landing_dip"),
        ]
        for column, title, caption, page_key, button_key in actions:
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


def _render_results() -> None:
    job = get_job()
    result = st.session_state.get("result")
    if job is not None and job.processed > 0:
        st.markdown("### نتائج المعالجة الحالية")
        st.caption("نتائج أولية. أكمل المعالجة من صفحة الفيديو أو الكاميرا.", text_alignment="right")
        data = job.live_stats(include_history=False)
        render_metrics(data)
        render_details(data)
    elif result and result.get("has_analysis"):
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
        if heatmap:
            st.image(heatmap, caption="الخريطة الحرارية", use_container_width=True)


def render() -> None:
    render_session_bar()
    _render_landing()
    if has_analysis_result() or get_job() is not None:
        st.markdown('<div class="landing-results-divider"></div>', unsafe_allow_html=True)
        _render_results()
