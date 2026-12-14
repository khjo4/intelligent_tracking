"""CSV exports and an Arabic PDF report built only from measured results."""
#تقرير باللغة العربية
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from config import arabic_name, direction_label, ensure_dirs
from modules.errors import ExportError
from modules.formatting import format_duration, format_fps
from modules.text_render import arabic_font_path, shape_arabic

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def write_counts_csv(path: str | Path, result: dict) -> Path:  # تكتب أعداد الأجسام الفريدة وتكرار الكشف في CSV
    """Write unique counts and repeated detection frequencies."""
    import csv

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    unique_counts = result.get("unique_counts") or {}
    frequency = result.get("frequency_counts") or {}
    names = sorted(set(unique_counts) | set(frequency))
    with destination.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_name", "class_name_ar", "unique_count", "detection_frequency"])
        for name in names:
            writer.writerow([name, arabic_name(name), int(unique_counts.get(name, 0)), int(frequency.get(name, 0))])
        writer.writerow([])
        writer.writerow(["metric", "value"])
        for key in (
            "total_detections",
            "unique_tracks",
            "people",
            "vehicles",
            "cars",
            "motorcycles",
            "buses",
            "trucks",
            "buses_trucks",
            "crossing_total",
            "processed_frames",
            "avg_processing_fps",
            "algorithm_fps",
            "processing_time_sec",
            "compute_time_sec",
        ):
            writer.writerow([key, result.get(key, "")])
    return destination


def matplotlib_shapes_arabic() -> bool:  # هل matplotlib يشكّل النص العربي بنفسه؟
    """True when matplotlib applies bidi and joining while drawing text.

    Matplotlib 3.6 and later lay Arabic out through libraqm (``FT2Font._layout``).
    Passing an already reshaped visual string through that layout reverses it and
    draws the letters disconnected.
    """
    try:
        from matplotlib.ft2font import FT2Font
    except ImportError:
        return False
    return callable(getattr(FT2Font, "_layout", None))


def chart_text(text: str) -> str:  # تجهّز النص العربي لرسوم matplotlib
    """Text stored on a matplotlib artist.

    Current matplotlib shapes logical Arabic itself, so the chart receives the
    original string. A build without that layout still needs the visual form.
    """
    value = "" if text is None else str(text)
    if matplotlib_shapes_arabic():
        return value
    return shape_arabic(value)


def _font_properties():  # ترجع خصائص الخط العربي للرسوم
    path = arabic_font_path()
    if not path:
        return None
    font_manager.fontManager.addfont(path)
    # Logical Arabic is shaped by the Arabic face. DejaVu supplies parentheses
    # and other Latin glyphs that some Arabic fonts do not include.
    name = font_manager.FontProperties(fname=path).get_name()
    return font_manager.FontProperties(family=[name, "DejaVu Sans"])


def _style_axis(axis, prop) -> None:  # تطبّق الخط العربي على العنوان والمحاور
    """Apply one Arabic font to the title, axes, ticks, and legend."""
    if prop is None:
        return
    for text in (axis.title, axis.xaxis.label, axis.yaxis.label):
        text.set_fontproperties(prop)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontproperties(prop)
    legend = axis.get_legend()
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_fontproperties(prop)
    title = legend.get_title()
    if title is not None:
        title.set_fontproperties(prop)


def _bar_figure(labels: list[str], values: list[float], title: str, prop):  # ترسم مخطط أعمدة
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.bar(range(len(values)), values, color="#2F6FED")
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels([chart_text(label) for label in labels], rotation=25, ha="right")
    axis.set_title(chart_text(title), fontproperties=prop)
    _style_axis(axis, prop)
    figure.tight_layout()
    return figure


def _save_bar(path: Path, labels: list[str], values: list[float], title: str, prop) -> None:  # تحفظ مخطط الأعمدة كصورة
    figure = _bar_figure(labels, values, title, prop)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _pie_figure(labels: list[str], values: list[float], title: str, prop):  # ترسم مخطط دائري
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.pie(
        values,
        labels=[chart_text(label) for label in labels],
        autopct="%1.0f%%",
        textprops={"fontproperties": prop} if prop is not None else None,
    )
    axis.set_title(chart_text(title), fontproperties=prop)
    figure.tight_layout()
    return figure


def _save_pie(path: Path, labels: list[str], values: list[float], title: str, prop) -> None:  # تحفظ المخطط الدائري كصورة
    figure = _pie_figure(labels, values, title, prop)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _line_figure(timeline: list[dict], prop):  # ترسم مخطط العدّ عبر الزمن
    figure, axis = plt.subplots(figsize=(8, 4.2))
    times = [float(row.get("time_sec", 0)) for row in timeline]
    axis.plot(times, [row.get("detections", 0) for row in timeline], label=chart_text("اكتشافات الإطار"))
    axis.plot(times, [row.get("unique_cumulative", 0) for row in timeline], label=chart_text("المسارات التراكمية"))
    axis.set_xlabel(chart_text("الزمن (ثانية)"), fontproperties=prop)
    axis.set_ylabel(chart_text("العدد"), fontproperties=prop)
    axis.set_title(chart_text("العد عبر الزمن"), fontproperties=prop)
    legend = axis.legend()
    if prop is not None:
        for text in legend.get_texts():
            text.set_fontproperties(prop)
    _style_axis(axis, prop)
    figure.tight_layout()
    return figure


def _save_line(path: Path, timeline: list[dict], prop) -> None:  # تحفظ مخطط الزمن كصورة
    figure = _line_figure(timeline, prop)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def chart_images(result: dict, folder: Path) -> list[tuple[str, Path]]:  # تنشئ صور المخططات من الأعداد المقاسة
    """Create charts from measured counts. Empty series are skipped."""
    folder.mkdir(parents=True, exist_ok=True)
    prop = _font_properties()
    created: list[tuple[str, Path]] = []
    unique_counts = {key: int(value) for key, value in (result.get("unique_counts") or {}).items() if int(value) > 0}
    if unique_counts:
        labels = [arabic_name(name) for name in unique_counts]
        values = list(unique_counts.values())
        bar_path = folder / "classes_bar.png"
        pie_path = folder / "classes_pie.png"
        _save_bar(bar_path, labels, values, "الأجسام الفريدة حسب الفئة", prop)
        created.append(("توزيع الفئات", bar_path))
        if len(unique_counts) >= 2:
            _save_pie(pie_path, labels, values, "توزيع الفئات الفريدة", prop)
            created.append(("المخطط الدائري", pie_path))
    directions = {key: int(value) for key, value in (result.get("direction_counts") or {}).items() if int(value) > 0}
    if directions:
        path = folder / "directions.png"
        _save_bar(
            path,
            [direction_label(name) for name in directions],
            list(directions.values()),
            "اتجاه الحركة لكل مسار",
            prop,
        )
        created.append(("الاتجاهات", path))
    timeline = result.get("timeline") or []
    if len(timeline) >= 2:
        path = folder / "timeline.png"
        _save_line(path, timeline, prop)
        created.append(("العد عبر الزمن", path))
    return created


# Viewers paint these as stray marks beside colons and numbers. Keep them out of drawn text.
_BIDI_MARKS = dict.fromkeys(
    map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"),
    None,
)


def strip_bidi_marks(text: str) -> str:  # تزيل علامات الاتجاه المخفية من النص
    return str(text).translate(_BIDI_MARKS)


def prepare_mixed_line(text: str) -> str:  # ترجع السطر المنطقي بدون علامات الاتجاه
    """Logical line with bidi control marks removed.

    Times stay in clock order because the label and the value are drawn as
    separate runs, not because LRM or RLM characters are embedded in the line.
    """
    return strip_bidi_marks(text)


def _is_arabic_char(char: str) -> bool:  # هل الحرف عربي؟
    code = ord(char)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
        or char in "،؛؟"
    )


def _run_kind(char: str) -> str | None:  # تحدّد نوع الحرف: عربي أو لاتيني/رقم
    """Arabic and Latin/digits are strong. Punctuation stays with the current run."""
    if char.isspace() or char in "/\\-–—.,:;×xX()[]":
        return None
    if _is_arabic_char(char):
        return "rtl"
    return "ltr"


def _value_runs(value: str) -> list[tuple[str, str]]:  # تقسّم القيمة إلى مقاطع عربية ومقاطع من اليسار لليمين
    """Split a value into Arabic runs and left-to-right runs such as ``00:28``."""
    runs: list[tuple[str, str]] = []
    buf: list[str] = []
    kind: str | None = None
    for char in value:
        current = _run_kind(char)
        if current is None or current == kind or kind is None:
            if kind is None and current is not None:
                kind = current
            buf.append(char)
            continue
        text = "".join(buf).strip()
        if text:
            runs.append((kind, text))
        kind = current
        buf = [char]
    if kind is not None:
        text = "".join(buf).strip()
        if text:
            runs.append((kind, text))
    return runs


def line_runs(text: str) -> list[tuple[str, str]]:  # تقسّم سطر PDF إلى مقاطع: العنوان يميناً والقيمة يساره
    """Runs for one PDF line, label on the right and the value to its left.

    A line without a colon stays one Arabic run. A ``label: value`` line is not
    passed through the bidi algorithm as a single string, so a timestamp cannot
    flip and no control mark is drawn.
    """
    raw = strip_bidi_marks(text).strip()
    if not raw:
        return []
    if ":" not in raw:
        return [("rtl", raw)]
    label, value = raw.split(":", 1)
    label = label.strip()
    value = value.strip()
    if not label:
        return [("rtl", raw)]
    runs: list[tuple[str, str]] = [("rtl", f"{label}:")]
    runs.extend(_value_runs(value))
    return runs


def pdf_draw_strings(text: str) -> list[str]:  # ترجع النصوص التي تُرسم فعلاً للسطر
    """Exact strings painted for one logical line. Control marks are never included."""
    shown: list[str] = []
    for kind, value in line_runs(text):
        shown.append(shape_arabic(value) if kind == "rtl" else value)
    return shown


def _latin_font_path() -> str | None:  # ترجع خطاً يدعم الحروف اللاتينية
    """A face that can draw filenames and other Latin values."""
    import matplotlib

    candidates = (
        Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    )
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return str(path)
    return None


def _font_covers(path: str, text: str) -> bool:  # هل الخط يغطي كل حروف النص؟
    from matplotlib.ft2font import FT2Font

    font = FT2Font(path)
    return all(char.isspace() or font.get_char_index(ord(char)) != 0 for char in text)


def _draw_pdf_runs(  # ترسم مقاطع النص من الحافة اليمنى
    pdf,
    strings: list[str],
    width: float,
    height: int,
    *,
    arabic_font: str,
    latin_font: str | None,
    size: int,
) -> None:
    """Paint runs from the right edge. The first string is the rightmost."""
    if not strings:
        pdf.ln(height)
        return
    gap = 1.2
    faces: list[str] = []
    widths: list[float] = []
    for item in strings:
        use_latin = bool(latin_font) and not _font_covers(arabic_font, item)
        face = "LatinFont" if use_latin else "AppFont"
        pdf.set_font(face, size=size)
        faces.append(face)
        widths.append(pdf.get_string_width(item))
    y = pdf.get_y()
    x = pdf.l_margin + width
    for item, item_width, face in zip(strings, widths, faces):
        x -= item_width
        if x < pdf.l_margin:
            x = pdf.l_margin
        pdf.set_xy(x, y)
        pdf.set_font(face, size=size)
        pdf.cell(item_width, height, item)
        x -= gap
    pdf.set_xy(pdf.l_margin, y + height)


def wrap_logical_line(text: str, width: float, measure) -> list[str]:  # تلفّ السطر المنطقي قبل معالجة الاتجاه
    """Wrap logical text before bidi, so a colon is not stranded on the next line."""
    words = prepare_mixed_line(text).split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        if not word:
            continue
        trial = word if not current else f"{current} {word}"
        try:
            fits = float(measure(trial)) <= float(width)
        except (TypeError, ValueError):
            fits = True
        if fits or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def report_source_label(result: dict) -> str:  # ترجع اسم الملف فقط بدون مسار الرفع
    """Filename only. Full upload paths are not printed in the PDF."""
    raw = result.get("source_name")
    if raw is None or not str(raw).strip():
        return "—"
    text = str(raw).strip()
    if text.startswith("webcam:"):
        return text
    from modules.video_processor import display_video_name

    name = display_video_name(text)
    return name or "—"


def report_paragraphs(result: dict) -> list[str]:  # ترجع أسطر التقرير العربية قبل التشكيل واللف
    """Logical Arabic lines for the PDF, before shaping and wrapping."""
    lines = [
        "هذا التقرير مبني على قياسات جلسة المعالجة الحالية فقط.",
        f"المصدر: {report_source_label(result)}",
        f"نوع المصدر: {result.get('source_type', '—')}",
        f"الأبعاد: {result.get('width', 0)} × {result.get('height', 0)}",
        f"معدل إطارات الفيديو: {format_fps(result.get('video_fps'))}",
        f"مدة الفيديو: {format_duration(result.get('video_duration_sec'))}",
        f"الإطارات المعالجة: {int(result.get('processed_frames') or 0)} من {int(result.get('total_frames') or 0)}",
        f"بداية المعالجة: {result.get('started_at', '—')}",
        f"نهاية المعالجة: {result.get('finished_at', '—')}",
        f"مدة المعالجة الفعلية: {format_duration(result.get('processing_time_sec'))}",
        f"زمن حساب الرؤية: {format_duration(result.get('compute_time_sec'))}",
        f"متوسط سرعة المعالجة مع الواجهة: {format_fps(result.get('avg_processing_fps'))} إطار/ث",
        f"سرعة خوارزمية الرؤية: {format_fps(result.get('algorithm_fps'))} إطار/ث",
        f"جهاز التنفيذ: {result.get('device', 'cpu')}",
        f"إجمالي الاكتشافات عبر الإطارات: {int(result.get('total_detections') or 0)}",
        f"المسارات الفريدة: {int(result.get('unique_tracks') or 0)}",
        f"الأشخاص: {int(result.get('people') or 0)}",
        f"المركبات: {int(result.get('vehicles') or 0)}",
        f"السيارات: {int(result.get('cars') or 0)}",
        f"الدراجات النارية: {int(result.get('motorcycles') or 0)}",
        f"الحافلات والشاحنات: {int(result.get('buses_trucks') or 0)}",
        f"أحداث عبور الخط: {int(result.get('crossing_total') or 0)}",
    ]
    settings = result.get("settings") or {}
    if settings:
        selected = settings.get("classes")
        class_text = (
            "كل الفئات"
            if settings.get("all_classes")
            else "، ".join(arabic_name(name) for name in (selected or []))
        )
        lines.extend(
            (
                f"عتبة الثقة: {settings.get('conf')}",
                f"حجم الإدخال: {settings.get('imgsz')}",
                f"الفئات: {class_text or '—'}",
            )
        )
    return lines


def generate_pdf_report(result: dict, destination: Path | None = None) -> Path:  # تنشئ تقرير PDF وترفض إنشاءه إذا لم تُعالج بيانات
    """Build a PDF report. The file is refused when nothing was processed."""
    if not result or int(result.get("processed_frames") or 0) <= 0:
        raise ExportError("لا توجد نتائج معالجة كافية لإنشاء التقرير")
    font_path = arabic_font_path()
    if not font_path:
        raise ExportError("لم يتم العثور على خط عربي مثل Tahoma أو Arial لإنشاء ملف PDF")
    ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = destination or (REPORTS_DIR / f"report_{stamp}.pdf")
    target.parent.mkdir(parents=True, exist_ok=True)
    chart_dir = target.parent / f"charts_{stamp}"
    charts = chart_images(result, chart_dir)

    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font("AppFont", "", font_path)
    latin_font = _latin_font_path()
    if latin_font and latin_font != font_path:
        pdf.add_font("LatinFont", "", latin_font)
    else:
        latin_font = None
    pdf.add_page()

    def write_ar(text: str, size: int = 12, height: int = 8) -> None:  # تكتب سطراً عربياً في PDF مع اللف
        # Wrap the logical line first, then paint each run. A label and its
        # value are separate cells, so times stay in clock order without LRM/RLM.
        pdf.set_font("AppFont", size=size)
        width = pdf.epw
        for line in wrap_logical_line(text, width, pdf.get_string_width):
            _draw_pdf_runs(
                pdf,
                pdf_draw_strings(line),
                width,
                height,
                arabic_font=font_path,
                latin_font=latin_font,
                size=size,
            )

    write_ar("تقرير نظام كشف وتتبع الأجسام", size=18, height=12)
    pdf.ln(2)
    for paragraph in report_paragraphs(result):
        write_ar(paragraph)
    pdf.ln(2)
    write_ar(
        "طرح الخلفية يكتشف مناطق متحركة ولا يعرف نوعها. YOLO يتعرف على فئات الأجسام حتى إن كانت ثابتة. "
        "السرعة بالكيلومتر في الساعة تقديرية ولا تُعد قياساً حقيقياً إلا بعد معايرة الكاميرا ومعرفة مسافة حقيقية في المشهد."
    )

    def add_image(title: str, image_path: Path) -> None:  # تضيف صفحة بصورة وعنوان
        if not image_path.is_file():
            return
        pdf.add_page()
        write_ar(title, size=14, height=10)
        pdf.image(str(image_path), x=15, w=180)

    snapshot = result.get("snapshot")
    if snapshot:
        add_image("آخر إطار معالج", Path(snapshot))
    heatmap = result.get("heatmap_png")
    if heatmap:
        add_image("الخريطة الحرارية لمواقع الأجسام", Path(heatmap))
    for title, image in charts:
        add_image(title, image)
    if not charts:
        pdf.ln(2)
        write_ar("لم تتوفر بيانات كافية لرسم مخططات التوزيع.")
    pdf.output(str(target))
    return target


def preview_image(image, width: int = 720):  # تصغّر صورة المعاينة بدون تغيير القياسات
    """Shrink a preview image for the interface without changing measured frames."""
    if image is None:
        return None
    height, current_width = image.shape[:2]
    if current_width <= width:
        return image
    scale = width / float(current_width)
    return cv2.resize(image, (width, max(1, int(height * scale))))
