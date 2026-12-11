"""Deleting a history item removes only the app's own saved files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.history_cleanup import (
    clear_deleted_session,
    delete_history_entry,
    path_inside,
)
from modules.video_processor import _load_index


STAMP = "20261204_133830_421601_4c50efdd"


def _layout(tmp_path: Path) -> dict[str, Path]:
    folders = {
        "uploads_dir": tmp_path / "uploads",
        "videos_dir": tmp_path / "outputs" / "videos",
        "csv_dir": tmp_path / "outputs" / "csv",
        "frames_dir": tmp_path / "outputs" / "frames",
        "heatmaps_dir": tmp_path / "outputs" / "heatmaps",
        "reports_dir": tmp_path / "reports",
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    (folders["uploads_dir"] / ".gitkeep").write_text("")
    return folders


def test_delete_removes_the_run_and_leaves_the_rest(tmp_path: Path):
    folders = _layout(tmp_path)
    upload = folders["uploads_dir"] / "clip.mp4"
    upload.write_bytes(b"input")
    (folders["uploads_dir"] / ".content-index.json").write_text(
        json.dumps({"abc": {"name": "clip.mp4", "size": 5, "original": "clip.mp4"}}),
        encoding="utf-8",
    )
    video = folders["videos_dir"] / f"processed_{STAMP}.mp4"
    video.write_bytes(b"out")
    kept = folders["videos_dir"] / "processed_20260101_010101_000001_aaaaaaaa.mp4"
    kept.write_bytes(b"keep")
    for folder, name in (
        (folders["csv_dir"], f"detections_{STAMP}.csv"),
        (folders["csv_dir"], f"counts_{STAMP}.csv"),
        (folders["frames_dir"], f"snapshot_{STAMP}.jpg"),
        (folders["heatmaps_dir"], f"heatmap_{STAMP}.jpg"),
    ):
        (folder / name).write_bytes(b"x")
    (folders["csv_dir"] / f"session_{STAMP}.json").write_text(
        json.dumps({"stamp": STAMP, "source_type": "file", "source_path": str(upload)}),
        encoding="utf-8",
    )
    report = folders["reports_dir"] / "report_20261204_133845.pdf"
    report.write_bytes(b"pdf")
    charts = folders["reports_dir"] / "charts_20261204_133845"
    charts.mkdir()
    (charts / "classes_bar.png").write_bytes(b"png")
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"secret")

    state = {
        "result": {"output_video": str(video), "source_path": str(upload), "has_analysis": True},
        "last_report": str(report),
        "video_path": str(upload),
        "dip_video": str(upload),
        "video_label": "clip.mp4",
        "video_meta": object(),
    }
    removed = delete_history_entry(
        video,
        report,
        uploads_dir=folders["uploads_dir"],
        roots=(folders["uploads_dir"], tmp_path / "outputs", folders["reports_dir"]),
        **{key: folders[key] for key in ("videos_dir", "csv_dir", "frames_dir", "heatmaps_dir", "reports_dir")},
    )
    assert clear_deleted_session(state, removed) is True
    assert state["result"] is None
    assert state["last_report"] is None
    assert state["video_path"] is None
    assert not video.exists()
    assert not upload.exists()
    assert not report.exists()
    assert not charts.exists()
    assert not (folders["csv_dir"] / f"detections_{STAMP}.csv").exists()
    assert not (folders["frames_dir"] / f"snapshot_{STAMP}.jpg").exists()
    assert kept.exists()
    assert outside.exists()
    assert (folders["uploads_dir"] / ".gitkeep").exists()
    assert _load_index(folders["uploads_dir"]) == {}


def test_delete_refuses_traversal_and_outside_manifests(tmp_path: Path):
    folders = _layout(tmp_path)
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"no")
    video = folders["videos_dir"] / f"processed_{STAMP}.mp4"
    video.write_bytes(b"out")
    (folders["csv_dir"] / f"session_{STAMP}.json").write_text(
        json.dumps({"source_path": str(secret)}),
        encoding="utf-8",
    )
    roots = (folders["uploads_dir"], tmp_path / "outputs", folders["reports_dir"])
    removed = delete_history_entry(video, None, uploads_dir=folders["uploads_dir"], roots=roots, **{
        key: folders[key] for key in ("videos_dir", "csv_dir", "frames_dir", "heatmaps_dir", "reports_dir")
    })
    assert secret.exists()
    assert not video.exists()
    assert path_inside(folders["uploads_dir"] / ".." / "secret.mp4", roots) is None
    assert path_inside(folders["uploads_dir"], roots) is None
    assert all(path == path.resolve() for path in removed)
    assert secret.resolve() not in {path.resolve() for path in removed}


def test_history_offers_an_arabic_delete_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    videos = tmp_path / "videos"
    reports = tmp_path / "reports"
    videos.mkdir()
    reports.mkdir()
    (videos / f"processed_{STAMP}.mp4").write_bytes(b"v")
    monkeypatch.setattr("views.reports.VIDEOS_DIR", videos)
    monkeypatch.setattr("views.reports.REPORTS_DIR", reports)
    monkeypatch.setattr("views.reports.CSV_DIR", tmp_path / "csv")
    monkeypatch.setattr("views.reports.FRAMES_DIR", tmp_path / "frames")
    monkeypatch.setattr("views.reports.HEATMAPS_DIR", tmp_path / "heat")
    monkeypatch.setattr("views.reports.UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr("views.reports.OUTPUTS_DIR", tmp_path / "outputs")

    def _render():
        from ui.state import init_state
        from views.reports import render

        init_state()
        render()

    app = AppTest.from_function(_render, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    labels = [item.label for item in app.button]
    assert "حذف" in labels
    text = "\n".join(str(item.value) for item in app.markdown)
    assert "هل أنت متأكد من حذف هذا الفيديو؟ لا يمكن التراجع" in text
