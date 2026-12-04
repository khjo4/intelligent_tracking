"""Application pages registered with Streamlit navigation."""

from __future__ import annotations

import streamlit as st

NAV_PAGES: dict = {}

# url path, Arabic title, icon, default. Render functions are attached in build_pages.
PAGE_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("home", "الرئيسية", ":material/dashboard:", True),
    ("analysis", "التحليل", ":material/smart_display:", False),
    ("reports", "التقارير", ":material/monitoring:", False),
    ("lab", "مختبر المعالجة", ":material/tune:", False),
)


def build_pages() -> dict[str, list]:
    """Register the four sidebar pages. Call this once per script run."""
    from views.analysis import render as render_analysis
    from views.home import render as render_home
    from views.lab import render as render_lab
    from views.reports import render as render_reports

    renderers = {
        "home": render_home,
        "analysis": render_analysis,
        "reports": render_reports,
        "lab": render_lab,
    }
    pages: dict[str, list] = {}
    NAV_PAGES.clear()
    group = []
    for url, title, icon, is_default in PAGE_SPECS:
        page = st.Page(renderers[url], title=title, icon=icon, url_path=url, default=is_default)
        group.append(page)
        NAV_PAGES[url] = page
    pages[""] = group
    return pages
