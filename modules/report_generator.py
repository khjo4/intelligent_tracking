"""CSV exports and an Arabic PDF report built only from measured results."""

from __future__ import annotations

import re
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


def write_counts_csv(path: str | Path, result: dict) -> Path:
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


def _font_properties():
    path = arabic_font_path()
    if not path:
        return None
    font_manager.fontManager.addfont(path)
    # One Arabic face. A Latin fallback splits presentation forms and disconnects letters.
    return font_manager.FontProperties(fname=path)


def _style_axis(axis, prop) -> None:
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


def _save_bar(path: Path, labels: list[str], values: list[float], title: str, prop) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.bar(range(len(values)), values, color="#2F6FED")
    axis.set_xticks(range(len(labels)))
    shaped = [shape_arabic(label) for label in labels]
    axis.set_xticklabels(shaped, rotation=25, ha="right")
    axis.set_title(shape_arabic(title), fontproperties=prop)
    _style_axis(axis, prop)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _save_pie(path: Path, labels: list[str], values: list[float], title: str, prop) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.pie(
        values,
        labels=[shape_arabic(label) for label in labels],
        autopct="%1.0f%%",
        textprops={"fontproperties": prop} if prop is not None else None,
    )
    axis.set_title(shape_arabic(title), fontproperties=prop)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _save_line(path: Path, timeline: list[dict], prop) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.2))
    times = [float(row.get("time_sec", 0)) for row in timeline]
    axis.plot(times, [row.get("detections", 0) for row in timeline], label=shape_arabic("اكتشافات الإطار"))
    axis.plot(times, [row.get("unique_cumulative", 0) for row in timeline], label=shape_arabic("المسارات التراكمية"))
    axis.set_xlabel(shape_arabic("الزمن (ثانية)"), fontproperties=prop)
    axis.set_ylabel(shape_arabic("العدد"), fontproperties=prop)
    axis.set_title(shape_arabic("العد عبر الزمن"), fontproperties=prop)
    legend = axis.legend()
    if prop is not None:
        for text in legend.get_texts():
            text.set_fontproperties(prop)
    _style_axis(axis, prop)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def chart_images(result: dict, folder: Path) -> list[tuple[str, Path]]:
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


# Times and dates must stay left-to-right. A bare colon inside RTL text swaps 00:28 into 28:00.
_LTR_NUMBER = re.compile(r"[0-9]+(?:[:./\-][0-9]+)+|[0-9]+(?:\.[0-9]+)?")


def prepare_mixed_line(text: str) -> str:
    """Keep label colons with the Arabic word and numeric runs in LTR order.

    Left-to-right marks wrap each number or timestamp. python-bidi rejects LRI
    isolates, so the marks are LRM characters.
    """
    value = re.sub(r":(?!\d)", ":\u200f", str(text))
    return _LTR_NUMBER.sub(lambda match: "\u200e" + match.group(0) + "\u200e", value)


def wrap_logical_line(text: str, width: float, measure) -> list[str]:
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


def report_source_label(result: dict) -> str:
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


def report_paragraphs(result: dict) -> list[str]:
    """Logical Arabic lines for the PDF, before shaping and wrapping."""
    from modules.formatting import format_duration, format_fps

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


def generate_pdf_report(result: dict, destination: Path | None = None) -> Path:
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
    pdf.add_page()

    def write_ar(text: str, size: int = 12, height: int = 8) -> None:
        # Shape each wrapped logical line. Shaping the whole paragraph first
        # lets multi_cell split a colon onto the next visual line.
        pdf.set_font("AppFont", size=size)
        width = pdf.epw
        for line in wrap_logical_line(text, width, pdf.get_string_width):
            pdf.set_x(pdf.l_margin)
            pdf.cell(width, height, shape_arabic(line), align="R", new_x="LMARGIN", new_y="NEXT")

    write_ar("تقرير نظام كشف وتتبع الأجسام", size=18, height=12)
    pdf.ln(2)
    for paragraph in report_paragraphs(result):
        write_ar(paragraph)
    pdf.ln(2)
    write_ar(
        "طرح الخلفية يكتشف مناطق متحركة ولا يعرف نوعها. YOLO يتعرف على فئات الأجسام حتى إن كانت ثابتة. "
        "السرعة بالكيلومتر في الساعة تقديرية ولا تُعد قياساً حقيقياً إلا بعد معايرة الكاميرا ومعرفة مسافة حقيقية في المشهد."
    )

    def add_image(title: str, image_path: Path) -> None:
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


def preview_image(image, width: int = 720):
    """Shrink a preview image for the interface without changing measured frames."""
    if image is None:
        return None
    height, current_width = image.shape[:2]
    if current_width <= width:
        return image
    scale = width / float(current_width)
    return cv2.resize(image, (width, max(1, int(height * scale))))
