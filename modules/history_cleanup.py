"""Delete one history item and only the files the app itself saved for it."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

_STAMP = re.compile(r"^(?:processed|detections|counts|snapshot|heatmap|session)_(\d{8}_\d{6}_\d+_[0-9a-fA-F]{8})")
_REPORT_STAMP = re.compile(r"^report_(\d{8}_\d{6})")


def artifact_stamp(name: str) -> str | None:  # ترجع رقم المعالجة من اسم ملف الإخراج
    """Return the processing id embedded in an output filename."""
    match = _STAMP.match(Path(str(name)).name)
    return match.group(1) if match else None


def path_inside(path: Path, roots: tuple[Path, ...]) -> Path | None:  # ترجع المسار فقط إذا كان داخل مجلد مسموح
    """Resolve ``path`` only when the real file stays inside one allowed root.

    The root folder itself is refused, and a symlink whose target leaves the
    root is refused, so a crafted name cannot delete something outside the app.
    """
    try:
        if ".." in Path(path).parts:
            return None
        resolved = path.resolve()
    except OSError:
        return None
    if not resolved.exists():
        return None
    for root in roots:
        try:
            base = root.resolve()
        except OSError:
            continue
        if resolved == base or not resolved.is_relative_to(base):
            continue
        if resolved.is_symlink():
            return None
        return resolved
    return None


def _manifest_source(csv_dir: Path, stamp: str) -> str:  # تقرأ اسم المصدر من ملف الجلسة
    manifest = csv_dir / f"session_{stamp}.json"
    if not manifest.is_file():
        return ""
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("source_path") or "")


def related_history_paths(  # تجمع كل الملفات المرتبطة بعنصر من السجل
    video: Path | None,
    report: Path | None,
    *,
    videos_dir: Path,
    csv_dir: Path,
    frames_dir: Path,
    heatmaps_dir: Path,
    reports_dir: Path,
) -> list[Path]:
    """Output video, its CSV/snapshot/heatmap/json, the paired PDF, and chart folder."""
    found: list[Path] = []
    stamp = artifact_stamp(video.name) if video is not None else None
    if video is not None:
        found.append(Path(video))
    folders = (videos_dir, csv_dir, frames_dir, heatmaps_dir)
    if stamp:
        for folder in folders:
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name.startswith(".") or not path.is_file():
                    continue
                if artifact_stamp(path.name) == stamp:
                    found.append(path)
        source = _manifest_source(csv_dir, stamp)
        if source:
            found.append(Path(source))
    if report is not None:
        found.append(Path(report))
        match = _REPORT_STAMP.match(Path(report).name)
        if match:
            charts = reports_dir / f"charts_{match.group(1)}"
            if charts.is_dir():
                found.append(charts)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in found:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def delete_inside(paths: list[Path], roots: tuple[Path, ...]) -> list[Path]:  # تحذف الملفات داخل المجلدات المسموحة وترجع المحذوف
    """Delete files and chart folders that resolve inside ``roots``. Return what was removed."""
    removed: list[Path] = []
    for path in paths:
        safe = path_inside(path, roots)
        if safe is None or safe.name == ".gitkeep" or safe.name.startswith("."):
            continue
        try:
            if safe.is_dir():
                if not safe.name.startswith("charts_"):
                    continue
                shutil.rmtree(safe)
            else:
                safe.unlink()
        except OSError:
            continue
        removed.append(safe)
    return removed


def delete_history_entry(  # تحذف عنصراً من السجل مع ملفاته
    video: Path | None,
    report: Path | None,
    *,
    videos_dir: Path,
    csv_dir: Path,
    frames_dir: Path,
    heatmaps_dir: Path,
    reports_dir: Path,
    uploads_dir: Path,
    roots: tuple[Path, ...],
) -> list[Path]:
    """Delete one history item's files and drop a removed upload from the index."""
    paths = related_history_paths(
        video,
        report,
        videos_dir=videos_dir,
        csv_dir=csv_dir,
        frames_dir=frames_dir,
        heatmaps_dir=heatmaps_dir,
        reports_dir=reports_dir,
    )
    removed = delete_inside(paths, roots)
    from modules.video_processor import forget_upload

    try:
        uploads_root = uploads_dir.resolve()
    except OSError:
        uploads_root = None
    if uploads_root is not None:
        for path in removed:
            try:
                if path.parent.resolve() == uploads_root:
                    forget_upload(path)
            except OSError:
                continue
    return removed


def session_paths(state: dict) -> list[str]:
    """Paths the open session is showing, so a delete can clear them."""
    found: list[str] = []
    result = state.get("result")
    if isinstance(result, dict):
        for key in (
            "output_video",
            "detections_csv",
            "counts_csv",
            "snapshot",
            "heatmap_png",
            "source_path",
        ):
            value = result.get(key)
            if value:
                found.append(str(value))
    for key in ("last_report", "video_path", "dip_video"):
        value = state.get(key)
        if value:
            found.append(str(value))
    return found


def clear_deleted_session(state: dict, removed: list[Path]) -> bool:  # تمسح من الجلسة كل ما يشير لملف محذوف
    """Drop session fields that still point at a file this delete removed."""
    gone = {path.resolve() for path in removed}
    names = {path.name for path in removed}

    def matches(value: object) -> bool:  # هل القيمة تشير إلى ملف محذوف؟
        if not value:
            return False
        candidate = Path(str(value))
        if candidate.name in names:
            return True
        try:
            return candidate.resolve() in gone
        except OSError:
            return False

    changed = False
    result = state.get("result")
    if isinstance(result, dict) and any(
        matches(result.get(key))
        for key in ("output_video", "detections_csv", "counts_csv", "snapshot", "heatmap_png", "source_path")
    ):
        state["result"] = None
        state["result_error"] = None
        changed = True
    if matches(state.get("last_report")):
        state["last_report"] = None
        changed = True
    if matches(state.get("video_path")) or matches(state.get("dip_video")):
        for key in ("video_path", "dip_video", "video_meta", "dip_meta", "video_label"):
            state[key] = None
        changed = True
    return changed
