"""App tests for the video page and the processing controls."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from modules.sample_media import generate_motion_sample
from ui.jobs import reset_jobs_for_tests


@pytest.fixture(autouse=True)
def _clear_jobs():
    reset_jobs_for_tests()
    yield
    reset_jobs_for_tests()


def _button(app, label: str):
    matches = [button for button in app.button if button.label == label]
    assert matches, f"missing button {label}"
    return matches[0]


def _nodes(app, element_type: str) -> list:
    return [node for node in app if getattr(node, "type", None) == element_type]


def _jpeg(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (12, 8), (30, 60, 90)).save(path, format="JPEG")


def _render_video_page():
    from ui.jobs import reset_jobs_for_tests as _reset
    from ui.state import init_state
    from views.video_analysis import render

    init_state()
    _reset()
    render()


def _render_runner(source="unused", ready=True):
    from ui.runner import render_runner
    from ui.state import init_state

    init_state()
    render_runner("file", source, ready=ready, key_prefix="file")


def _option_index(options, name: str) -> int:
    for index, option in enumerate(options):
        if name in str(option):
            return index
    raise AssertionError(f"{name} not in {options}")


def test_list_uploaded_videos_is_newest_first_and_skips_placeholders(tmp_path: Path):
    from views.video_analysis import list_uploaded_videos

    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / "notes.txt").write_text("ignore")
    (tmp_path / "still.jpg").write_bytes(b"jpeg")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "hidden.mp4").write_bytes(b"no")
    older = tmp_path / "older.mp4"
    newer = tmp_path / "newer.MOV"
    older.write_bytes(b"old")
    newer.write_bytes(b"new")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))

    found = list_uploaded_videos(tmp_path)

    assert [path.name for path in found] == ["newer.MOV", "older.mp4"]
    assert list_uploaded_videos(tmp_path / "missing") == []


def test_video_page_shows_motion_settings_previous_uploads_and_preview(tmp_path: Path, monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    import views.video_analysis as video_page

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / ".gitkeep").write_text("")
    (uploads / "notes.txt").write_text("ignore")
    older = generate_motion_sample(uploads / "older.avi", width=64, height=48, frames=3, fps=8)
    newer = generate_motion_sample(uploads / "newer.avi", width=64, height=48, frames=3, fps=8)
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    monkeypatch.setattr(video_page, "UPLOADS_DIR", uploads)

    app = AppTest.from_function(_render_video_page, default_timeout=60)
    app.session_state["video_path"] = str(newer.resolve())
    app.run()
    assert not app.exception

    labels = [item.label for item in app.expander]
    assert "إعدادات خط العد والخريطة الحرارية والسرعة" in labels
    assert "معاينة الفيديو الأصلي" in labels
    assert any(box.label == "تفعيل خط العد الافتراضي" for box in app.checkbox)
    assert any(box.label == "إظهار الخريطة الحرارية فوق الإطار" for box in app.checkbox)
    assert any(slider.label == "بداية الخط X" for slider in app.slider)
    assert _nodes(app, "video"), "source preview should include a video player"

    selector = app.selectbox(key="previous_upload_choice")
    shown = [str(option) for option in selector.options]
    assert _option_index(shown, "newer.avi") < _option_index(shown, "older.avi")
    assert not any(".gitkeep" in option or "notes.txt" in option for option in shown)
    assert Path(app.session_state["video_path"]).resolve() == newer.resolve()

    app = selector.select(str(older.resolve())).run()
    assert not app.exception
    assert Path(app.session_state["video_path"]).resolve() == older.resolve()
    assert any(item.value == "تم اختيار الفيديو المحفوظ" for item in app.success)
    assert "معاينة الفيديو الأصلي" in [item.label for item in app.expander]


def test_video_page_hides_source_preview_without_a_file(tmp_path: Path, monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    import views.video_analysis as video_page

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "saved.mp4").write_bytes(b"not-a-decodable-video")
    monkeypatch.setattr(video_page, "UPLOADS_DIR", uploads)

    app = AppTest.from_function(_render_video_page, default_timeout=60)
    app.run()
    assert not app.exception
    assert "معاينة الفيديو الأصلي" not in [item.label for item in app.expander]
    shown = [str(option) for option in app.selectbox(key="previous_upload_choice").options]
    assert any(option.endswith("saved.mp4") or option == "saved.mp4" for option in shown)


def test_start_stays_disabled_while_paused():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    class PausedJob:
        source_type = "file"
        status = "paused"
        processed = 3
        frame_idx = 2
        settings = {"chunk_size": 2}
        last_annotated = None
        last_mask = None
        last_flow = None

        def live_stats(self, include_history: bool = False) -> dict:
            _ = include_history
            return {"total_frames": 8, "has_analysis": True, "processed_frames": 3}

        def pause(self) -> None:
            self.status = "paused"

        def resume(self) -> None:
            self.status = "running"

        def close(self) -> None:
            return None

    def script(job):
        from ui.jobs import set_job as _set_job
        from ui.runner import render_runner
        from ui.state import init_state

        init_state()
        _set_job(job)
        render_runner("file", "unused", ready=True, key_prefix="file")

    app = AppTest.from_function(script, kwargs={"job": PausedJob()}, default_timeout=60)
    app.run()
    assert not app.exception
    assert _button(app, "بدء").disabled
    assert not _button(app, "استئناف").disabled
    assert not _button(app, "إيقاف").disabled
    assert _button(app, "إيقاف مؤقت").disabled
    assert any("مقفلة" in item.value for item in app.caption)
    assert any(item.value == "متوقف مؤقتاً." for item in app.info)


def test_completed_result_shows_processed_video_and_reports(tmp_path: Path):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    video = tmp_path / "processed.mp4"
    snapshot = tmp_path / "snapshot.jpg"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    _jpeg(snapshot)

    app = AppTest.from_function(_render_runner, default_timeout=60)
    app.session_state["result"] = {
        "source_type": "file",
        "has_analysis": True,
        "total_detections": 2,
        "output_video": str(video),
        "snapshot": str(snapshot),
    }
    app.run()
    assert not app.exception
    assert _nodes(app, "video"), "processed mp4 should be shown in a player"
    assert any(button.label == "تنزيل الفيديو المعالج" for button in app.download_button)
    reports = _button(app, "عرض التقارير الكاملة")
    assert reports.help == "الرسوم وملفات CSV وPDF"
    assert not reports.disabled
    captions = [caption for image in app.image for caption in image.captions]
    assert "آخر إطار محفوظ" in captions
    assert not any("مقفلة" in item.value for item in app.caption)
    assert not _button(app, "بدء").disabled


def test_runner_ignores_missing_snapshot_and_output_video(tmp_path: Path):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_render_runner, default_timeout=60)
    app.session_state["result"] = {
        "source_type": "file",
        "has_analysis": True,
        "snapshot": str(tmp_path / "removed.jpg"),
        "output_video": str(tmp_path / "removed.mp4"),
    }
    app.run()
    assert not app.exception
    assert _nodes(app, "video") == []
    captions = [caption for image in app.image for caption in image.captions]
    assert "آخر إطار محفوظ" not in captions
    assert any(button.label == "تنزيل الفيديو المعالج" for button in app.download_button) is False
    assert any(item.value == "ملف الفيديو المعالج غير موجود." for item in app.caption)
    assert _button(app, "عرض التقارير الكاملة").label == "عرض التقارير الكاملة"


def test_finished_job_shows_processed_video(tmp_path: Path):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    video = tmp_path / "done.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)

    class FinishedJob:
        source_type = "file"
        status = "running"
        processed = 4
        frame_idx = 4
        settings = {"chunk_size": 2}
        last_annotated = None
        last_mask = None
        last_flow = None

        def live_stats(self, include_history: bool = False) -> dict:
            _ = include_history
            return {"total_frames": 4, "has_analysis": True, "processed_frames": 4}

        def process_chunk(self, _chunk: int) -> bool:
            self.status = "finished"
            return True

        def build_result(self) -> dict:
            return {
                "source_type": "file",
                "has_analysis": True,
                "processed_frames": 4,
                "output_video": str(video),
                "snapshot": str(tmp_path / "missing-frame.jpg"),
            }

        def close(self) -> None:
            return None

    def script(job):
        from ui.jobs import set_job as _set_job
        from ui.runner import render_runner
        from ui.state import init_state

        init_state()
        _set_job(job)
        render_runner("file", "unused", ready=True, key_prefix="file")

    app = AppTest.from_function(script, kwargs={"job": FinishedJob()}, default_timeout=60)
    app.run()
    assert not app.exception
    assert any(item.value == "اكتملت المعالجة" for item in app.success)
    assert _nodes(app, "video")
    assert any(button.label == "تنزيل الفيديو المعالج" for button in app.download_button)
    assert _button(app, "عرض التقارير الكاملة")
    captions = [caption for image in app.image for caption in image.captions]
    assert "آخر إطار محفوظ" not in captions


def test_large_video_bytes_are_read_once_per_session(tmp_path: Path, monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    from ui import downloads

    monkeypatch.setattr(downloads, "_INLINE_CACHE_LIMIT", 4)
    video = tmp_path / "large.mp4"
    payload = b"0123456789abcdef"
    video.write_bytes(payload)
    reads = {"n": 0}
    original = Path.read_bytes

    def counting(self, *args, **kwargs):
        if Path(self) == video:
            reads["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting)

    def script(path, expected):
        from pathlib import Path as FilePath

        from ui.downloads import file_bytes

        assert file_bytes(FilePath(path)) == expected
        assert file_bytes(FilePath(path)) == expected

    app = AppTest.from_function(
        script,
        kwargs={"path": str(video), "expected": payload},
        default_timeout=30,
    )
    app.run()
    assert not app.exception
    assert reads["n"] == 1
    cached = app.session_state["_large_download"]
    assert cached[1] == payload
