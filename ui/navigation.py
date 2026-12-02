"""Application pages registered with Streamlit navigation."""

from __future__ import annotations

import streamlit as st

NAV_PAGES: dict = {}


def build_pages() -> dict[str, list]:
    """Create grouped sidebar pages. Call this once per script run."""
    from views.about import render as render_about
    from views.comparison import render as render_comparison
    from views.home import render as render_home
    from views.image_processing import render as render_dip
    from views.live_camera import render as render_camera
    from views.motion_analysis import render as render_motion
    from views.reports import render as render_reports
    from views.video_analysis import render as render_video

    # Material Symbols (not emoji) so the sidebar uses one consistent icon set.
    groups = [
        ("", [("home", "الرئيسية", ":material/dashboard:", render_home, True)]),
        (
            "ابدأ التحليل",
            [
                ("video", "تحليل الفيديو", ":material/smart_display:", render_video, False),
                ("camera", "الكاميرا", ":material/videocam:", render_camera, False),
            ],
        ),
        (
            "النتائج",
            [
                ("motion", "تحليل الحركة", ":material/route:", render_motion, False),
                ("reports", "التقارير", ":material/monitoring:", render_reports, False),
            ],
        ),
        (
            "أدوات إضافية",
            [
                ("dip", "تقنيات المعالجة", ":material/tune:", render_dip, False),
                ("compare", "مقارنة الخوارزميات", ":material/difference:", render_comparison, False),
            ],
        ),
        ("معلومات", [("about", "حول المشروع", ":material/menu_book:", render_about, False)]),
    ]
    pages: dict[str, list] = {}
    NAV_PAGES.clear()
    for group_name, specs in groups:
        group_pages = []
        for url, title, icon, function, is_default in specs:
            page = st.Page(function, title=title, icon=icon, url_path=url, default=is_default)
            group_pages.append(page)
            NAV_PAGES[url] = page
        pages[group_name] = group_pages
    return pages
