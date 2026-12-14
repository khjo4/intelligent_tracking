"""Display names for stored uploads.

Saved files are ``YYYYMMDD_HHMMSS_micro_token_original.ext``. The interface
shows the original filename, and keeps Latin names in one direction.
"""

from __future__ import annotations

import re
from pathlib import Path

# stamp, microseconds, 8-hex token, then the sanitized original name.
_STORED_NAME = re.compile(
    r"^\d{8}_\d{6}_\d+_[0-9a-fA-F]{8}_(?P<body>.+)$"
)


def stored_body(filename: str) -> str | None:  # ترجع اسم الملف الأصلي بدون بادئة التخزين
    """Return the original-looking tail of an internal upload name."""
    match = _STORED_NAME.match(Path(str(filename)).name)
    if match is None:
        return None
    body = match.group("body").strip()
    return body or None


def display_filename(value: str | None) -> str:  # ترجع اسم الملف للعرض بدون المسار أو البادئة
    """File name or stream tail, without a directory and without the storage prefix."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if "://" in text:
        leaf = text.split("?")[0].rstrip("/").split("/")[-1]
        return leaf or text
    leaf = text.replace("\\", "/").rstrip("/").split("/")[-1]
    if not leaf:
        return text
    return stored_body(leaf) or leaf
