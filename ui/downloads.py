"""Shared file checks and download buttons for analysis results."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_INLINE_CACHE_LIMIT = 32 * 1024 * 1024


def existing_file(path: str | Path | None) -> Path | None:
    """Return ``path`` only when it points at a real file.

    Missing results, empty strings, and non-path values stay out of
    ``st.video`` and ``st.image``.
    """
    if path is None or isinstance(path, bool) or not isinstance(path, (str, Path)):
        return None
    text = str(path).strip()
    if not text:
        return None
    file_path = Path(text)
    try:
        if file_path.is_file():
            return file_path
    except OSError:
        return None
    return None


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_file_bytes(path: str, mtime_ns: int, size: int) -> bytes:
    _ = (mtime_ns, size)
    return Path(path).read_bytes()


def file_bytes(file_path: Path) -> bytes:
    """Read a download once per file version.

    Modest files stay in Streamlit's data cache. A larger video is kept as a
    single session entry so a rerun does not read it from disk again.
    """
    stat = file_path.stat()
    signature = (str(file_path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    if stat.st_size <= _INLINE_CACHE_LIMIT:
        return _cached_file_bytes(*signature)
    cached = st.session_state.get("_large_download")
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == signature:
        return cached[1]
    payload = file_path.read_bytes()
    st.session_state["_large_download"] = (signature, payload)
    return payload


def download_button(path: str | Path, label: str, *, key_prefix: str = "dl") -> bool:
    """Offer a cached download when the file exists. Warn when it does not."""
    file_path = existing_file(path)
    if file_path is None:
        name = Path(str(path)).name if path else "الملف"
        st.warning(f"الملف غير موجود: {name}")
        return False
    stat = file_path.stat()
    payload = file_bytes(file_path)
    st.download_button(
        label,
        data=payload,
        file_name=file_path.name,
        key=f"{key_prefix}_{file_path.name}_{stat.st_mtime_ns}",
    )
    return True
