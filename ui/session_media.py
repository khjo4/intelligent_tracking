"""Shared video/result session helpers so pages stay connected."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from modules.errors import VideoOpenError
from modules.video_processor import display_video_name, probe_video


def remember_video(path: str | Path, *, label: str | None = None):
    """Store one shared video used by analysis, DIP, and comparison pages."""
    meta = probe_video(path)
    resolved = str(Path(meta.path))
    st.session_state.video_path = resolved
    st.session_state.video_meta = meta
    st.session_state.dip_video = resolved
    st.session_state.dip_meta = meta
    if label:
        st.session_state.video_label = label
    else:
        st.session_state.video_label = display_video_name(resolved)
    return meta


def get_shared_video() -> tuple[str | None, object | None]:
    """Return the active video path and metadata, repairing meta when needed."""
    path = st.session_state.get("video_path") or st.session_state.get("dip_video")
    if not path:
        return None, None
    if not Path(path).is_file():
        st.session_state.video_path = None
        st.session_state.dip_video = None
        st.session_state.video_meta = None
        st.session_state.dip_meta = None
        return None, None

    meta = st.session_state.get("video_meta") or st.session_state.get("dip_meta")
    if meta is None or getattr(meta, "path", None) != path:
        try:
            meta = probe_video(path)
            st.session_state.video_path = path
            st.session_state.video_meta = meta
            st.session_state.dip_video = path
            st.session_state.dip_meta = meta
        except VideoOpenError:
            return path, None
    return path, meta


def has_analysis_result() -> bool:
    result = st.session_state.get("result")
    return bool(result and result.get("has_analysis"))


def page_ref(key: str):
    """Return a registered navigation page, if available."""
    from ui.navigation import NAV_PAGES

    return NAV_PAGES.get(key)


def link_page(key: str, label: str) -> None:
    """Render a navigation button when the page exists."""
    page = page_ref(key)
    if page is None:
        st.caption(label)
        return
    # Prefer switch_page: page_link conflicts with the local pages/ folder.
    if st.button(label, key=f"goto_{key}_{label}", use_container_width=True):
        st.switch_page(page)


def render_session_bar(
    *,
    need_video: bool = False,
    need_result: bool = False,
) -> str | None:
    """Show shared session status and context-specific links when needed."""
    path, meta = get_shared_video()
    result = st.session_state.get("result") if has_analysis_result() else None

    bits: list[str] = []
    if path:
        internal = Path(path).name
        friendly = display_video_name(path)
        label = st.session_state.get("video_label")
        name = label if label and label not in {internal, friendly} else (friendly or internal)
        frames = getattr(meta, "frame_count", None) if meta is not None else None
        detail = f" ({int(frames)} إطار)" if frames else ""
        st.markdown(
            f'<p class="session-line" dir="rtl">الفيديو المشترك: '
            f'<bdi dir="ltr">{html.escape(str(name))}</bdi>{html.escape(detail)}</p>',
            unsafe_allow_html=True,
        )
    elif need_video:
        bits.append("لا يوجد فيديو مشترك بعد.")

    if result:
        bits.append("يوجد تحليل محفوظ في هذه الجلسة.")
    elif need_result:
        bits.append("لا توجد نتائج تحليل بعد.")

    if bits:
        st.caption(" | ".join(bits))

    if need_video and not path:
        cols = st.columns(2)
        with cols[0]:
            link_page("analysis", "التحليل")
        with cols[1]:
            link_page("lab", "مختبر المعالجة")
        return None

    if need_result and not result:
        link_page("analysis", "بدء التحليل")
        return path

    return path
