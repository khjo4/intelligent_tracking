"""Session-aware file reads for download buttons.

Modest files stay in Streamlit's data cache. A larger video is kept as a
single session entry so a rerun does not read it from disk again.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_INLINE_CACHE_LIMIT = 32 * 1024 * 1024


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_file_bytes(path: str, mtime_ns: int, size: int) -> bytes:
    _ = (mtime_ns, size)
    return Path(path).read_bytes()


def file_bytes(file_path: Path) -> bytes:
    """Read a file once per version for the current session."""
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


def download_file(path: str | Path, label: str, *, key: str | None = None) -> None:
    """Offer a download when the file is still on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        st.warning(f"الملف غير موجود: {file_path.name}")
        return
    stat = file_path.stat()
    payload = file_bytes(file_path)
    button_key = key or f"dl_{file_path.name}_{stat.st_mtime_ns}"
    st.download_button(label, data=payload, file_name=file_path.name, key=button_key)
