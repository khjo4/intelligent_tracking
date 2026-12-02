"""Arabic text rendering for the HUD and PDF reports.

OpenCV's built-in fonts cannot draw Arabic glyphs. Pillow is used with a
Windows Arabic-capable font, and ``arabic_reshaper`` plus ``python-bidi``
produce the correct visual order.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def arabic_font_path() -> str | None:
    """Return the first installed font file that can render Arabic text."""
    for path in FONT_CANDIDATES:
        if path.is_file():
            return str(path)
    return None


def shape_arabic(text: str) -> str:
    """Convert logical Arabic text into visual order for raster/PDF drawing."""
    if text is None:
        return ""
    value = str(text)
    if not value:
        return ""
    import arabic_reshaper
    from bidi.algorithm import get_display

    return get_display(arabic_reshaper.reshape(value))


@lru_cache(maxsize=8)
def _font(size: int, path: str):
    from PIL import ImageFont

    return ImageFont.truetype(path, size=size)


def draw_hud(frame_bgr: np.ndarray, lines: list[str], font_size: int = 22) -> np.ndarray:
    """Draw right-aligned Arabic lines on a copy of a BGR frame.

    If no Arabic font is available, the original frame is returned unchanged
    and the caller can draw an English fallback.
    """
    font_path = arabic_font_path()
    if not font_path or not lines:
        return frame_bgr
    from PIL import Image, ImageDraw

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = _font(int(font_size), font_path)
    y = 12
    for line in lines:
        shaped = shape_arabic(line)
        bbox = draw.textbbox((0, 0), shaped, font=font)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        x = max(8, image.width - width - 16)
        draw.rectangle((x - 8, y - 4, x + width + 8, y + height + 10), fill=(10, 16, 32))
        draw.text((x, y), shaped, font=font, fill=(255, 255, 255))
        y += height + 16
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
