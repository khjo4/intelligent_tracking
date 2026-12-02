"""Shared Streamlit theme. The project is Arabic and right-to-left."""

from __future__ import annotations

import html as html_lib
from pathlib import Path

import streamlit as st

_THEME_CSS = Path(__file__).with_name("theme.css")

_RTL_PATCHED = False


def _patch_rtl_text_defaults() -> None:
    """Streamlit defaults text_alignment to left; force right for Arabic."""
    global _RTL_PATCHED
    if _RTL_PATCHED:
        return

    from streamlit.delta_generator import DeltaGenerator

    for name in ("title", "header", "subheader", "caption", "markdown"):
        original = getattr(DeltaGenerator, name)

        def _make_wrapper(method):
            def wrapper(self, *args, **kwargs):
                kwargs.setdefault("text_alignment", "right")
                return method(self, *args, **kwargs)

            wrapper.__name__ = getattr(method, "__name__", "wrapper")
            wrapper.__doc__ = getattr(method, "__doc__", None)
            return wrapper

        setattr(DeltaGenerator, name, _make_wrapper(original))

    _RTL_PATCHED = True


def inject_css() -> None:
    """Inject stylesheet via st.html so it does not steal layout or kill scroll."""
    _patch_rtl_text_defaults()
    st.html(_THEME_CSS)


def render_brand_header() -> None:
    """Render the site identity above every page."""
    brand, = st.columns([1])
    with brand:
        st.markdown(
            """
            <div class="brand-header" dir="rtl">
              <strong>كشف وتتبع الأجسام</strong>
              <span>تحليل الفيديو والحركة بالذكاء الاصطناعي</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_header(title: str, subtitle: str = "") -> None:
    """Plain course-project title using the project Cairo font."""
    safe_title = html_lib.escape(title)
    subtitle_html = (
        f'<p style="margin:0.35rem 0 0;color:rgba(232,238,249,0.65);'
        f'font-size:1rem;font-family:Cairo,Tahoma,sans-serif;'
        f'direction:rtl;text-align:right;">{html_lib.escape(subtitle)}</p>'
        if subtitle
        else ""
    )
    st.markdown(
        f'<div class="rtl-block" dir="rtl">'
        f"<h1 style=\"margin:0;font-weight:700;\">{safe_title}</h1>"
        f"{subtitle_html}</div>",
        unsafe_allow_html=True,
    )
