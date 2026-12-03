"""Home dashboard layout, status strip, and heatmap guard."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

from views.home import (
    LANDING_ACTIONS,
    build_status_strip_html,
    count_real_files,
    heatmap_on_disk,
    job_needs_dashboard,
)

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class _Job:
    def __init__(self, processed: object = 0, status: str = "finished") -> None:
        self.processed = processed
        self.status = status

    def live_stats(self, include_history: bool = True) -> dict:
        _ = include_history
        return {
            "has_analysis": True,
            "total_detections": 2,
            "unique_tracks": 1,
            "people": 1,
            "vehicles": 0,
            "cars": 0,
            "motorcycles": 0,
            "buses_trucks": 0,
            "crossing_total": 0,
            "avg_processing_fps": 4.0,
            "processing_time_sec": 0.5,
            "device": "cpu",
            "algorithm_fps": 4.0,
            "compute_time_sec": 0.4,
            "video_duration_sec": 1.0,
            "processed_frames": self.processed,
            "total_frames": 8,
            "bicycles": 0,
            "dogs": 0,
            "cats": 0,
        }


def _markdown(app) -> str:
    return "\n".join(getattr(item, "value", "") or "" for item in app.markdown)


def _labels(app) -> list[str]:
    return [getattr(item, "label", "") for item in app.button]


def _expander_labels(app) -> list[str]:
    return [getattr(item, "label", "") for item in app.expander]


def test_landing_actions_cover_six_pages_without_a_demo():
    assert len(LANDING_ACTIONS) == 6
    assert [item[2] for item in LANDING_ACTIONS] == [
        "video",
        "camera",
        "dip",
        "motion",
        "reports",
        "compare",
    ]
    titles = [item[0] for item in LANDING_ACTIONS]
    assert titles == [
        "تحليل فيديو",
        "الكاميرا",
        "تقنيات المعالجة",
        "تحليل الحركة",
        "التقارير",
        "مقارنة الخوارزميات",
    ]
    assert all("تجريب" not in title and "demo" not in title.lower() for title in titles)


def test_count_real_files_skips_gitkeep_hidden_and_directories(tmp_path: Path):
    assert count_real_files(tmp_path / "missing") == 0
    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / ".hidden").write_text("skip")
    (tmp_path / "processed.mp4").write_bytes(b"video")
    (tmp_path / "report.pdf").write_bytes(b"pdf")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "inner.mp4").write_bytes(b"inner")
    assert count_real_files(tmp_path) == 2
    assert count_real_files(tmp_path / "processed.mp4") == 0


def test_job_needs_dashboard_for_active_or_processed_jobs():
    assert job_needs_dashboard(None) is False
    assert job_needs_dashboard(_Job(0, "finished")) is False
    assert job_needs_dashboard(_Job(0, "error")) is False
    assert job_needs_dashboard(_Job(0, "running")) is True
    assert job_needs_dashboard(_Job(0, "paused")) is True
    assert job_needs_dashboard(_Job(4, "finished")) is True
    assert job_needs_dashboard(_Job("none", "finished")) is False


def test_heatmap_on_disk_rejects_missing_paths(tmp_path: Path):
    missing = tmp_path / "heatmap.png"
    folder = tmp_path / "frames"
    folder.mkdir()
    image = tmp_path / "real.png"
    image.write_bytes(_TINY_PNG)
    assert heatmap_on_disk(None) is False
    assert heatmap_on_disk("") is False
    assert heatmap_on_disk(12) is False
    assert heatmap_on_disk(missing) is False
    assert heatmap_on_disk(str(missing)) is False
    assert heatmap_on_disk(folder) is False
    assert heatmap_on_disk(image) is True
    assert heatmap_on_disk(str(image)) is True


def test_status_strip_is_rtl_and_escapes_the_model_name():
    markup = build_status_strip_html(
        model_name='yolo11n.pt"><script>',
        weights_present=False,
        device="CPU",
        device_note="GPU غير متاح",
        videos=3,
        reports=2,
    )
    assert 'dir="rtl"' in markup
    assert "yolo11n.pt" in markup
    assert "<script>" not in markup
    assert "الأوزان غير موجودة" in markup
    assert "is-missing" in markup
    assert "CPU" in markup
    assert "3 فيديو · 2 تقرير" in markup
    present = build_status_strip_html(
        model_name="yolo11n.pt",
        weights_present=True,
        device="GPU",
        device_note="CUDA متاح",
        videos=0,
        reports=0,
    )
    assert "الأوزان موجودة" in present
    assert "is-ok" in present


def test_describe_compute_device_uses_the_cached_probe(monkeypatch: pytest.MonkeyPatch):
    import modules.system_info as system_info

    monkeypatch.setattr(system_info, "cuda_available", lambda: False)
    assert system_info.describe_compute_device(prefer_gpu=False) == ("CPU", "GPU غير متاح")
    assert system_info.describe_compute_device(prefer_gpu=True) == ("CPU", "GPU غير متاح")
    monkeypatch.setattr(system_info, "cuda_available", lambda: True)
    assert system_info.describe_compute_device(prefer_gpu=False) == ("CPU", "GPU متاح")
    assert system_info.describe_compute_device(prefer_gpu=True) == ("GPU", "CUDA متاح")


def test_cuda_available_caches_and_survives_a_failed_probe(monkeypatch: pytest.MonkeyPatch):
    import modules.system_info as system_info

    calls = {"n": 0}

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            calls["n"] += 1
            return False

    class _Torch:
        cuda = _Cuda()

    system_info.reset_cuda_cache()
    monkeypatch.setitem(sys.modules, "torch", _Torch())
    try:
        assert system_info.cuda_available() is False
        assert system_info.cuda_available() is False
        assert calls["n"] == 1
        system_info.reset_cuda_cache()

        class _Broken:
            class cuda:
                @staticmethod
                def is_available() -> bool:
                    raise RuntimeError("cuda init failed")

        monkeypatch.setitem(sys.modules, "torch", _Broken())
        assert system_info.cuda_available() is False
        assert system_info.cuda_available() is False
    finally:
        system_info.reset_cuda_cache()


def test_collect_runtime_info_reuses_the_cuda_probe(monkeypatch: pytest.MonkeyPatch):
    import modules.system_info as system_info

    monkeypatch.setattr(system_info, "cuda_available", lambda: False)
    info = system_info.collect_runtime_info()
    assert info["CUDA"] == "غير متاح"
    assert info["Python"]
    monkeypatch.setattr(system_info, "cuda_available", lambda: True)
    assert system_info.collect_runtime_info()["CUDA"] == "متاح"


def _smoke_home_landing() -> None:
    from ui.navigation import NAV_PAGES, build_pages
    from ui.state import init_state
    from views.home import LANDING_ACTIONS, render

    build_pages()
    missing = [key for _, _, key, _ in LANDING_ACTIONS if key not in NAV_PAGES]
    if missing:
        raise AssertionError(f"action cards point at unknown pages: {missing}")
    init_state()
    render()


def _smoke_home_missing_heatmap() -> None:
    from pathlib import Path

    import streamlit as st

    from ui.jobs import reset_jobs_for_tests
    from ui.state import init_state
    from views.home import render

    reset_jobs_for_tests()
    init_state()
    st.session_state.result = {
        "has_analysis": True,
        "heatmap_png": str(Path("/tmp") / "it-missing-heatmap-305c.png"),
        "total_detections": 1,
        "unique_tracks": 1,
        "people": 1,
    }
    render()


def _smoke_home_with_heatmap() -> None:
    import base64
    import tempfile
    from pathlib import Path

    import streamlit as st

    from ui.jobs import reset_jobs_for_tests
    from ui.state import init_state
    from views.home import render

    reset_jobs_for_tests()
    init_state()
    folder = Path(tempfile.mkdtemp(prefix="it-home-heat-"))
    heatmap = folder / "heatmap.png"
    heatmap.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
    )
    st.session_state.result = {
        "has_analysis": True,
        "heatmap_png": str(heatmap),
        "total_detections": 4,
        "unique_tracks": 2,
        "people": 1,
        "vehicles": 1,
        "cars": 1,
    }
    render()


def _smoke_home_running_job() -> None:
    import streamlit as st

    from ui.jobs import reset_jobs_for_tests, set_job
    from ui.state import init_state
    from views.home import render

    class _RunningJob:
        processed = 0
        status = "running"

    reset_jobs_for_tests()
    init_state()
    st.session_state.result = None
    set_job(_RunningJob())
    try:
        render()
    finally:
        reset_jobs_for_tests()


def _smoke_home_active_job() -> None:
    import streamlit as st

    from ui.jobs import reset_jobs_for_tests, set_job
    from ui.state import init_state
    from views.home import render

    class _ProcessedJob:
        processed = 3
        status = "running"

        def live_stats(self, include_history: bool = True) -> dict:
            _ = include_history
            return {
                "total_detections": 2,
                "unique_tracks": 1,
                "people": 1,
                "vehicles": 0,
                "cars": 0,
                "motorcycles": 0,
                "buses_trucks": 0,
                "crossing_total": 0,
                "avg_processing_fps": 4.0,
                "processing_time_sec": 0.5,
                "device": "cpu",
                "algorithm_fps": 4.0,
                "compute_time_sec": 0.4,
                "video_duration_sec": 1.0,
                "processed_frames": 3,
                "total_frames": 8,
                "bicycles": 0,
                "dogs": 0,
                "cats": 0,
            }

    reset_jobs_for_tests()
    init_state()
    st.session_state.result = None
    set_job(_ProcessedJob())
    try:
        render()
    finally:
        reset_jobs_for_tests()


def _assert_clean(app, name: str) -> None:
    assert not app.exception, f"{name}: {app.exception}"
    assert not list(app.error), f"{name}: {list(app.error)}"


@pytest.mark.parametrize(
    ("script", "expects_dashboard"),
    [
        (_smoke_home_landing, False),
        (_smoke_home_missing_heatmap, True),
        (_smoke_home_with_heatmap, True),
        (_smoke_home_running_job, True),
        (_smoke_home_active_job, True),
    ],
)
def test_home_apptest_smoke(script, expects_dashboard: bool):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(script, default_timeout=60)
    app.run()
    _assert_clean(app, script.__name__)
    text = _markdown(app)
    labels = _labels(app)
    assert "حالة النظام" in text
    if "شاهد المشهد" in text:
        assert text.index("حالة النظام") < text.index("شاهد المشهد")
    assert sum(label == "ابدأ الآن  ←" for label in labels) == 6
    assert all("تجريب" not in label and "demo" not in label.lower() for label in labels)
    assert "yolo11n.pt" in text
    assert "فيديو" in text and "تقرير" in text
    from modules.system_info import describe_compute_device

    device, note = describe_compute_device(prefer_gpu=False)
    assert device in text
    assert note in text
    if expects_dashboard:
        assert "لوحة النتائج" in text
        assert text.index("لوحة النتائج") < text.index("شاهد المشهد")
        assert "نظرة عامة" in _expander_labels(app)
    else:
        assert "لوحة النتائج" not in text
        assert "شاهد المشهد" in text
        assert "نظرة عامة" not in _expander_labels(app)
    captions = [caption for image in app.image for caption in image.captions]
    if script is _smoke_home_missing_heatmap:
        assert "فتح التقارير  ←" in labels
        assert "آخر نتائج التحليل" in text
        assert "الخريطة الحرارية" not in captions
    if script is _smoke_home_with_heatmap:
        assert "فتح التقارير  ←" in labels
        assert "الخريطة الحرارية" in captions
    if script is _smoke_home_running_job:
        assert "فتح التقارير  ←" not in labels
        assert "نتائج المعالجة الحالية" not in text
        infos = [getattr(item, "value", "") for item in app.info]
        assert any("المعالجة تعمل الآن" in value for value in infos)
    if script is _smoke_home_active_job:
        assert "فتح التقارير  ←" not in labels
        assert "نتائج المعالجة الحالية" in text
    if script is _smoke_home_landing:
        assert "فتح التقارير  ←" not in labels
