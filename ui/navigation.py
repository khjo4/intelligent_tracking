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


def page_url(key: str) -> str:
    """Public path. The home page is the app root, not ``/home``."""
    return "" if key == "home" else key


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
    for key, title, icon, is_default in PAGE_SPECS:
        page = st.Page(
            renderers[key],
            title=title,
            icon=icon,
            url_path=page_url(key),
            default=is_default,
        )
        group.append(page)
        NAV_PAGES[key] = page
    pages[""] = group
    return pages


def attach_home_alias(pages: dict[str, list]) -> dict[str, list]:
    """Serve ``/home`` as a hidden alias of the root page.

    The default page is only registered at ``/``. A direct ``/home`` visit
    otherwise opens Streamlit's English "Page not found" dialog.
    """
    from views.home import render as render_home

    alias = st.Page(
        render_home,
        title="الرئيسية",
        icon=":material/dashboard:",
        url_path="home",
        default=False,
        visibility="hidden",
    )
    pages.setdefault("", []).append(alias)
    return pages
