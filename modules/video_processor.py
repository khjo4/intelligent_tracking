"""Video, webcam, and IP-camera processing with explicit resource cleanup."""
#معالجة الفيديوات والكاميرات والبثات
from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    CSV_DIR,
    DETECTION_CSV_FIELDS,
    FRAMES_DIR,
    HEATMAPS_DIR,
    OUTPUTS_DIR,
    OUTPUTS_MAX_BYTES,
    REPORTS_DIR,
    REPORTS_MAX_BYTES,
    STORAGE_MAX_AGE_SECONDS,
    UPLOADS_DIR,
    UPLOADS_MAX_BYTES,
    VIDEOS_DIR,
    ensure_dirs,
)
from modules.errors import CameraError, VideoOpenError
from modules.filenames import display_filename
from modules.pipeline import FramePipeline

logger = logging.getLogger(__name__)
_CAPTURE_LOCK = threading.Lock()
_SAVE_LOCK = threading.Lock()
_FFMPEG_OPTIONS = "rtsp_transport;tcp|stimeout;7000000|max_delay;500000"
_UPLOAD_CHUNK = 1024 * 1024
_RETENTION_GRACE_SECONDS = 120
_BLOCKED_STREAM_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.google.internal.",
}
_INDEX_NAME = ".content-index.json"


@dataclass
class VideoMetadata:  # خصائص الفيديو المقاسة
    """Measured properties of a video file. Unknown values stay at zero."""

    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float
    fourcc: str


def validate_stream_url(url: str) -> str:  # تقبل روابط HTTP/RTSP فقط وترفض أي رابط غير آمن
    """Accept HTTP(S) and RTSP URLs and reject every other scheme or unsafe target."""
    value = (url or "").strip()
    if not value or len(value) > 2048:
        raise CameraError("عنوان البث فارغ أو أطول من الحد المسموح")
    if any(character in value for character in "\r\n\t \\") or any(ord(character) < 32 for character in value):
        raise CameraError("عنوان البث فارغ أو يحتوي على مسافات غير مسموحة")
    try:
        parsed = urllib.parse.urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise CameraError("عنوان البث غير صالح") from exc
    if parsed.scheme.lower() not in {"http", "https", "rtsp", "rtsps"}:
        raise CameraError("بروتوكول البث يجب أن يكون HTTP أو HTTPS أو RTSP")
    if not hostname or not parsed.netloc:
        raise CameraError("عنوان البث لا يحتوي على عنوان الجهاز أو المنفذ")
    if hostname.lower().rstrip(".") in _BLOCKED_STREAM_HOSTS:
        raise CameraError("عنوان البث غير مسموح")
    if port is not None and not 1 <= int(port) <= 65535:
        raise CameraError("منفذ البث غير صالح")
    return value


def redact_stream_url(url: str) -> str:  # تحذف اسم المستخدم وكلمة المرور من الرابط
    """Drop userinfo from a stream URL so credentials are not shown or saved."""
    text = str(url or "")
    if "://" not in text:
        return text
    try:
        parsed = urllib.parse.urlsplit(text)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return "stream"
    if not parsed.scheme or not parsed.netloc or not hostname:
        return text if not parsed.netloc else f"{parsed.scheme}://***"
    host = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host}:{port}" if port else host
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))


def _iter_chunks(data, chunk_size: int):  # تقسّم البيانات المرفوعة إلى أجزاء
    size = max(1, int(chunk_size))
    if isinstance(data, (bytes, bytearray, memoryview)):
        view = bytes(data)
        for offset in range(0, len(view), size):
            yield view[offset : offset + size]
        return
    if hasattr(data, "read"):
        if hasattr(data, "seek"):
            try:
                data.seek(0)
            except OSError:
                pass
        while True:
            chunk = data.read(size)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            yield chunk
        return
    raise VideoOpenError("تعذر قراءة الملف المرفوع")


def read_upload_bounded(uploaded, max_bytes: int) -> bytes:  # تقرأ الملف المرفوع بأجزاء وترفض ما يزيد عن الحد
    """Read an upload in chunks and refuse anything past ``max_bytes``."""
    limit = int(max_bytes)
    size = getattr(uploaded, "size", None)
    if size is not None and int(size) > limit:
        raise VideoOpenError("حجم الملف أكبر من الحد المسموح")
    buffer = bytearray()
    for chunk in _iter_chunks(uploaded, min(_UPLOAD_CHUNK, limit + 1)):
        buffer.extend(chunk)
        if len(buffer) > limit:
            raise VideoOpenError("حجم الملف أكبر من الحد المسموح")
    return bytes(buffer)


def _safe_stem(original_name: str) -> str:  # تنظّف اسم الملف من الرموز غير الآمنة
    stem = Path(original_name or "").stem
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in stem)[:40]
    return safe or "video"


def _unique_destination(directory: Path, stem: str, suffix: str) -> Path:  # تنشئ مساراً فريداً للملف الجديد
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    token = uuid.uuid4().hex[:8]
    return directory / f"{stamp}_{token}_{stem}{suffix}"


def _load_index(directory: Path) -> dict[str, dict]:  # تحمّل فهرس الملفات المرفوعة
    path = directory / _INDEX_NAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    cleaned: dict[str, dict] = {}
    for key, value in payload.items():
        if isinstance(value, dict) and value.get("name"):
            record = {"name": str(value["name"]), "size": int(value.get("size") or 0)}
            original = value.get("original")
            if original:
                record["original"] = Path(str(original)).name
            cleaned[str(key)] = record
    return cleaned


def forget_upload(path: str | Path) -> None:  # تحذف ملفاً مرفوعاً من الفهرس
    """Drop one upload from the content index after the file itself is removed."""
    file_path = Path(path)
    directory = file_path.parent
    index = _load_index(directory)
    filename = file_path.name
    kept = {key: value for key, value in index.items() if value.get("name") != filename}
    if len(kept) != len(index):
        _write_index(directory, kept)


def _write_index(directory: Path, index: dict[str, dict]) -> None:  # تكتب الفهرس بأمان عبر ملف مؤقت
    path = directory / _INDEX_NAME
    temporary = directory / f".{_INDEX_NAME}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def display_video_name(value: str | Path | None) -> str:  # ترجع اسم الفيديو الأصلي إن عُرف
    """Original upload name when the content index knows it, else the readable tail."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    path = Path(text)
    leaf = path.name or display_filename(text)
    parent = path.parent
    if str(parent) not in {"", "."}:
        try:
            index = _load_index(parent)
        except OSError:
            index = {}
        for entry in index.values():
            if entry.get("name") == leaf and entry.get("original"):
                return str(entry["original"])
    return display_filename(text) or leaf


def is_allowed_video_name(name: str) -> bool:  # هل امتداد الملف فيديو مسموحاً؟
    return Path(name).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def save_upload(data, original_name: str, directory: Path, *, chunk_size: int = _UPLOAD_CHUNK) -> Path:  # تحفظ الفيديو المرفوع وتعيد استخدام ملف مطابق
    """Stream an uploaded video to disk and reuse a file with the same bytes.

    The upload is hashed while it is written, so a 1 GB file is not held in
    memory twice. Identical content returns the existing path. New files get
    a microsecond timestamp and a random suffix so two saves in the same
    second cannot overwrite each other.
    """
    suffix = Path(original_name or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoOpenError("صيغة غير مدعومة. الصيغ المسموحة هي MP4 و AVI و MOV")
    directory.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(original_name)
    temp_path = directory / f".{uuid.uuid4().hex}.partial"
    digest = hashlib.sha256()
    total = 0
    try:
        with temp_path.open("wb") as handle:
            for chunk in _iter_chunks(data, chunk_size):
                if not isinstance(chunk, (bytes, bytearray)):
                    raise VideoOpenError("تعذر قراءة الملف المرفوع")
                payload = bytes(chunk)
                total += len(payload)
                digest.update(payload)
                handle.write(payload)
        if total <= 0:
            raise VideoOpenError("الملف المرفوع فارغ")
        file_hash = digest.hexdigest()
        with _SAVE_LOCK:
            index = _load_index(directory)
            existing = index.get(file_hash)
            if existing:
                current = (directory / existing["name"]).resolve()
                try:
                    inside = current.is_relative_to(directory.resolve())
                except (OSError, ValueError):
                    inside = False
                if inside and current.is_file() and current.stat().st_size == total == int(existing.get("size") or -1):
                    temp_path.unlink(missing_ok=True)
                    return current
            destination = _unique_destination(directory, stem, suffix)
            os.replace(temp_path, destination)
            index[file_hash] = {
                "name": destination.name,
                "size": total,
                "original": Path(original_name or "").name or stem,
            }
            _write_index(directory, index)
    except VideoOpenError:
        temp_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise VideoOpenError("تعذر حفظ الملف المرفوع") from exc
    enforce_directory_cap(
        directory,
        max_bytes=UPLOADS_MAX_BYTES if directory.resolve() == UPLOADS_DIR.resolve() else max(total, UPLOADS_MAX_BYTES),
        max_age_seconds=STORAGE_MAX_AGE_SECONDS,
        protected={destination.resolve()},
    )
    return destination


def _fourcc_text(capture: cv2.VideoCapture) -> str:  # ترجع رمز الترميز (fourcc) نصاً
    value = int(capture.get(cv2.CAP_PROP_FOURCC))
    characters = [chr((value >> (8 * index)) & 0xFF) for index in range(4)]
    text = "".join(characters).strip()
    return text or "—"


def probe_video(path: str | Path) -> VideoMetadata:  # تفتح الفيديو وتقرأ خصائصه وتتأكد من فك إطار
    """Open a file, read its properties, and confirm that one frame decodes."""
    file_path = Path(path)
    if not file_path.is_file():
        raise VideoOpenError("ملف الفيديو غير موجود")
    if file_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoOpenError("صيغة غير مدعومة. الصيغ المسموحة هي MP4 و AVI و MOV")
    capture = cv2.VideoCapture(str(file_path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو. قد يكون الملف تالفاً أو الترميز غير مدعوم")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoOpenError("تعذر قراءة أي إطار من الفيديو")
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        if frame_count < 0:
            frame_count = 0
        duration = frame_count / fps if fps > 1 and frame_count > 0 else 0.0
        return VideoMetadata(
            path=str(file_path),
            fps=fps if fps > 1 else 0.0,
            frame_count=max(0, frame_count),
            width=int(width),
            height=int(height),
            duration_sec=float(duration),
            fourcc=_fourcc_text(capture),
        )
    finally:
        capture.release()


def read_frames(path: str | Path, count: int, stride: int = 1) -> list[np.ndarray]:  # تقرأ عدداً من الإطارات بخطوة معيّنة
    """Read up to ``count`` frames, keeping one frame every ``stride`` frames."""
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو لقراءة العينة")
        index = 0
        step = max(1, int(stride))
        while len(frames) < int(count):
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(frame)
            index += 1
    finally:
        capture.release()
    if not frames:
        raise VideoOpenError("لم يتم قراءة أي إطار من الفيديو")
    return frames


def read_frame_at(path: str | Path, index: int) -> np.ndarray:  # تقرأ إطاراً معيّناً بحسب رقمه
    """Read one frame. Seeking is attempted first, then a sequential fallback."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو")
        target = max(0, int(index))
        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        current = None
        for _ in range(target + 1):
            ok, current = capture.read()
            if not ok:
                break
        if current is None:
            raise VideoOpenError("تعذر قراءة الإطار المطلوب")
        return current
    finally:
        capture.release()


def read_two_frames(path: str | Path, index: int) -> tuple[np.ndarray, np.ndarray]:  # تقرأ إطاراً والإطار الذي يليه
    """Read a frame and the frame that follows it."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoOpenError("تعذر فتح الفيديو")
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
        ok1, first = capture.read()
        ok2, second = capture.read()
        if not ok1 or not ok2 or first is None or second is None:
            raise VideoOpenError("يلزم إطاران متتاليان. اختر إطاراً أبكر داخل الفيديو")
        return first, second
    finally:
        capture.release()


def open_webcam(index: int) -> cv2.VideoCapture:  # تفتح الكاميرا المحلية
    """Open a local camera. On Windows, DirectShow avoids a long default timeout."""
    camera_index = int(index)
    if camera_index < 0 or camera_index > 10:
        raise CameraError("رقم الكاميرا يجب أن يكون بين 0 و 10")
    if sys.platform.startswith("win"):
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise CameraError("تعذر فتح الكاميرا. تأكد من توصيلها ومن أنها غير مستخدمة في تطبيق آخر")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    return capture


def open_ip_camera(url: str) -> cv2.VideoCapture:  # تفتح بثّ كاميرا HTTP أو RTSP
    """Open an HTTP or RTSP stream. The phone must expose a camera URL.

    FFmpeg options are process-wide, so concurrent sessions take a lock and
    restore the previous value as soon as the capture has been created.
    """
    stream = validate_stream_url(url)
    with _CAPTURE_LOCK:
        previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _FFMPEG_OPTIONS
        try:
            capture = cv2.VideoCapture(stream, cv2.CAP_FFMPEG)
        finally:
            if previous is None:
                os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            "تعذر الاتصال بالبث. تحقق من العنوان، ومن أن الهاتف والحاسوب على الشبكة نفسها، "
            "ومن أن تطبيق بث الكاميرا يعمل"
        )
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    return capture


def test_source(source, source_type: str) -> tuple[bool, str, np.ndarray | None]:  # تجرّب قراءة إطار واحد من المصدر ثم تغلقه
    """Try to read one frame. The capture is always released."""
    try:
        if source_type == "webcam":
            capture = open_webcam(int(source))
        elif source_type == "ip":
            capture = open_ip_camera(str(source))
        else:
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                capture.release()
                raise VideoOpenError("تعذر فتح ملف الفيديو")
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    except (CameraError, VideoOpenError) as exc:
        return False, str(exc), None
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            return False, "تم فتح المصدر لكن لم تصل أي صورة", None
        return True, "تم الاتصال وقراءة إطار بنجاح", frame
    finally:
        capture.release()


def open_writer(path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:  # تفتح كاتب الفيديو وتجرّب عدة ترميزات
    """Open a video writer, trying several codecs and falling back to AVI."""
    rate = float(fps) if fps and 1 < fps < 240 else 25.0
    size = (int(width), int(height))
    candidates = [
        ("avc1", path.with_suffix(".mp4")),
        ("H264", path.with_suffix(".mp4")),
        ("mp4v", path.with_suffix(".mp4")),
        ("MJPG", path.with_suffix(".avi")),
        ("XVID", path.with_suffix(".avi")),
    ]
    for codec, destination in candidates:
        writer = None
        created = not destination.exists()
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*codec), rate, size)
            if writer is not None and writer.isOpened():
                return writer, destination
        except cv2.error:
            logger.debug("video codec %s is unavailable", codec, exc_info=True)
        finally:
            if writer is not None and not writer.isOpened():
                writer.release()
                writer = None
        if destination.exists() and (created or destination.stat().st_size == 0):
            try:
                destination.unlink()
            except OSError:
                logger.debug("could not remove a partial video file", exc_info=True)
    raise VideoOpenError("تعذر إنشاء ملف الفيديو الناتج على هذا الجهاز")


def _file_fourcc(path: Path) -> str:  # ترجع رمز ترميز الملف
    capture = cv2.VideoCapture(str(path))
    try:
        return _fourcc_text(capture)
    finally:
        capture.release()


def is_browser_h264(path: Path) -> bool:  # هل الملف H.264 MP4 يشغّله المتصفح؟
    """True when the file is already an H.264 MP4 a browser can play."""
    if path.suffix.lower() != ".mp4":
        return False
    code = _file_fourcc(path).strip().lower()
    return code in {"avc1", "h264", "x264"}


def ensure_browser_mp4(path: Path) -> Path:  # تحوّل الفيديو إلى H.264 ليعمل في المتصفح
    """Re-encode to H.264 with faststart. Keep ``path`` if that fails.

    OpenCV often writes MPEG-4 Part 2 (``mp4v``), which ``st.video`` cannot
    play. imageio-ffmpeg ships a ffmpeg binary with libx264.
    """
    try:
        if not path.is_file():
            return path
        if is_browser_h264(path):
            return path
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.h264.mp4")
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        completed = subprocess.run(command, capture_output=True, check=False)
        if completed.returncode != 0 or not temporary.is_file() or temporary.stat().st_size <= 0:
            detail = completed.stderr.decode("utf-8", errors="replace")[-400:]
            logger.warning("h264 re-encode failed for %s: %s", path.name, detail.strip())
            temporary.unlink(missing_ok=True)
            return path
        destination = path.with_suffix(".mp4")
        if destination.resolve() == path.resolve():
            path.unlink()
            temporary.replace(path)
            return path
        destination.unlink(missing_ok=True)
        temporary.replace(destination)
        path.unlink(missing_ok=True)
        return destination
    except Exception:
        logger.exception("h264 re-encode failed for %s", path)
        return path


class StreamProcessor:  # تعالج ملفاً أو بثاً مباشراً على دفعات صغيرة
    """Process a file or a live stream in small chunks and release every resource."""

    def __init__(self, source, settings: dict, source_type: str, detector=None) -> None:  # تجهّز المصدر والإعدادات ومسارات الإخراج
        ensure_dirs()
        self.source = source
        self.settings = copy.deepcopy(dict(settings))
        self.source_type = source_type
        self._detector = detector
        self.meta: VideoMetadata | None = None
        self.cap: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self.csv_file = None
        self.csv_writer = None
        self.pipeline: FramePipeline | None = None
        self.frame_idx = 0
        self.processed = 0
        self.status = "running"
        self.error = None
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.active_time = 0.0
        self.compute_time = 0.0
        self.last_annotated = None
        self.last_original = None
        self.last_mask = None
        self.last_flow = None
        self.output_video: Path | None = None
        self.detections_csv: Path | None = None
        self.counts_csv: Path | None = None
        self.snapshot_path: Path | None = None
        self.heatmap_path: Path | None = None
        self.stride = max(1, int(self.settings.get("frame_stride", 1)))
        self._stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
        self.source_name = self._source_label()
        from modules.detector import resolve_model_path

        self.settings["model_path"] = str(resolve_model_path(self.settings.get("model_path")))
        try:
            self._open_capture()
            self.detections_csv = CSV_DIR / f"detections_{self._stamp}.csv"
            self.csv_file = open(self.detections_csv, "w", newline="", encoding="utf-8-sig")
            self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=DETECTION_CSV_FIELDS, extrasaction="ignore")
            self.csv_writer.writeheader()
        except Exception:
            self.close()
            self._discard_partial_outputs()
            raise

    def _discard_partial_outputs(self) -> None:  # تحذف ملفات الإخراج غير المكتملة
        for path in (self.detections_csv, self.output_video, self.counts_csv, self.snapshot_path, self.heatmap_path):
            if path is None:
                continue
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                logger.debug("could not remove a partial output", exc_info=True)

    def _source_label(self) -> str:  # ترجع وصف المصدر للعرض
        if self.source_type == "webcam":
            return f"webcam:{self.source}"
        text = str(self.source)
        if self.source_type == "ip" or "://" in text:
            return redact_stream_url(text)
        return display_video_name(text) or Path(text).name

    def _open_capture(self) -> None:  # تفتح مصدر الفيديو
        if self.source_type == "file":
            self.meta = probe_video(self.source)
            self.cap = cv2.VideoCapture(str(self.source))
            if self.cap is None or not self.cap.isOpened():
                raise VideoOpenError("تعذر إعادة فتح الفيديو للمعالجة")
        elif self.source_type == "webcam":
            self.cap = open_webcam(int(self.source))
        elif self.source_type == "ip":
            self.cap = open_ip_camera(str(self.source))
        else:
            raise VideoOpenError("نوع المصدر غير معروف")

    def pause(self) -> None:  # توقف المعالجة مؤقتاً
        if self.status == "running":
            self.status = "paused"

    def resume(self) -> None:  # تستأنف المعالجة
        if self.status == "paused":
            self.status = "running"

    def _ensure_pipeline(self, frame: np.ndarray) -> None:  # تجهّز خط المعالجة عند أول إطار
        if self.pipeline is not None and self.writer is not None:
            return
        height, width = frame.shape[:2]
        fps = 0.0
        if self.cap is not None:
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.meta and self.meta.fps > 1:
            fps = self.meta.fps
        if not fps or fps <= 1 or fps > 240:
            fps = 25.0
        if self._detector is None:
            from modules.detector import get_detector

            self._detector = get_detector(str(self.settings.get("model_path", "yolo11n.pt")))
        pipeline = FramePipeline(
            settings=self.settings,
            fps=fps,
            width=width,
            height=height,
            source_type=self.source_type,
            detector=self._detector,
        )
        output_fps = fps / float(self.stride)
        try:
            writer, output_video = open_writer(
                VIDEOS_DIR / f"processed_{self._stamp}.mp4",
                output_fps,
                width,
                height,
            )
        except Exception:
            self.writer = None
            raise
        self.pipeline = pipeline
        self.writer = writer
        self.output_video = output_video

    def process_chunk(self, frames_to_read: int = 3) -> bool:  # تعالج دفعة إطارات وترجع True عند انتهاء البث
        """Process a small batch. Returns True when the stream has ended."""
        if self.cap is None or self.status != "running":
            return self.status == "finished"
        chunk_started = time.perf_counter()
        target = max(1, int(frames_to_read)) * self.stride
        reads = 0
        reached_end = False
        first_processed = True
        try:
            while reads < target and self.status == "running":
                ok, frame = self.cap.read()
                reads += 1
                if not ok or frame is None:
                    reached_end = True
                    break
                self.frame_idx += 1
                if (self.frame_idx - 1) % self.stride != 0:
                    continue
                self._ensure_pipeline(frame)
                started = time.perf_counter()
                live = self.source_type != "file"
                packet = self.pipeline.process_frame(
                    frame,
                    self.frame_idx,
                    wall_time=time.perf_counter() if live else None,
                    collapse_stall=first_processed and live,
                )
                first_processed = False
                self.compute_time += time.perf_counter() - started
                self.processed += 1
                annotated = packet.annotated
                if annotated.shape[1] != frame.shape[1] or annotated.shape[0] != frame.shape[0]:
                    annotated = cv2.resize(annotated, (frame.shape[1], frame.shape[0]))
                if self.writer is not None:
                    self.writer.write(annotated)
                if self.csv_writer is not None:
                    for record in packet.records:
                        self.csv_writer.writerow(record)
                self.last_annotated = annotated
                self.last_original = frame
                self.last_mask = packet.mask
                self.last_flow = packet.flow
        except Exception:
            self.status = "error"
            raise
        finally:
            if self.csv_file is not None:
                self.csv_file.flush()
            self.active_time += time.perf_counter() - chunk_started
            if reached_end and self.status == "running":
                self.status = "finished"
        return self.status == "finished"

    def live_stats(self, *, include_history: bool = True) -> dict:  # ترجع الإحصاءات المقاسة حتى الآن
        """Statistics measured so far. Counts stay at zero until objects are seen."""
        if self.pipeline is not None:
            data = self.pipeline.snapshot(include_history=include_history)
        else:
            data = _empty_stats()
        active = self.active_time
        data.update(
            {
                "has_analysis": self.processed > 0,
                "source_name": self.source_name,
                "source_type": self.source_type,
                "width": self.pipeline.width if self.pipeline else (self.meta.width if self.meta else 0),
                "height": self.pipeline.height if self.pipeline else (self.meta.height if self.meta else 0),
                "video_fps": self.pipeline.fps if self.pipeline else (self.meta.fps if self.meta else 0.0),
                "total_frames": self.meta.frame_count if self.meta else 0,
                "video_duration_sec": self.meta.duration_sec if self.meta else 0.0,
                "processed_frames": self.processed,
                "frame_idx": self.frame_idx,
                "processing_time_sec": active,
                "compute_time_sec": self.compute_time,
                "avg_processing_fps": (self.processed / active) if active > 0 else 0.0,
                "algorithm_fps": (self.processed / self.compute_time) if self.compute_time > 0 else 0.0,
                "started_at": self.started_at,
                "output_video": None if self.output_video is None else str(self.output_video),
                "detections_csv": None if self.detections_csv is None else str(self.detections_csv),
                "snapshot": None if self.snapshot_path is None else str(self.snapshot_path),
                "heatmap_png": None if self.heatmap_path is None else str(self.heatmap_path),
                "status": self.status,
                "settings": dict(self.settings),
            }
        )
        return data

    def build_result(self) -> dict:  # تنهي الملفات وترجع النتيجة كقاموس
        """Finalize files and return a plain result dictionary."""
        if self.status == "running":
            self.status = "finished"
        self._release_writer()
        self._release_csv()
        if self.output_video is not None and self.output_video.is_file():
            self.output_video = ensure_browser_mp4(self.output_video)
        result = self.live_stats(include_history=True)
        result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result["settings"] = copy.deepcopy(dict(self.settings))
        result["error"] = self.error
        if self.last_annotated is not None:
            self.snapshot_path = FRAMES_DIR / f"snapshot_{self._stamp}.jpg"
            cv2.imwrite(str(self.snapshot_path), self.last_annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            result["snapshot"] = str(self.snapshot_path)
        if self.pipeline is not None and self.pipeline.heatmap.total > 0:
            base = self.last_original if self.last_original is not None else self.last_annotated
            if base is not None:
                heat = self.pipeline.heatmap.overlay(base, alpha=0.55)
                self.heatmap_path = HEATMAPS_DIR / f"heatmap_{self._stamp}.jpg"
                cv2.imwrite(str(self.heatmap_path), heat, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                result["heatmap_png"] = str(self.heatmap_path)
        from modules.report_generator import write_counts_csv

        self.counts_csv = CSV_DIR / f"counts_{self._stamp}.csv"
        write_counts_csv(self.counts_csv, result)
        result["counts_csv"] = str(self.counts_csv)
        source_path = str(self.source) if self.source_type == "file" else ""
        result["source_path"] = source_path
        manifest = CSV_DIR / f"session_{self._stamp}.json"
        manifest.write_text(
            json.dumps(
                {"stamp": self._stamp, "source_type": self.source_type, "source_path": source_path},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return result

    def _release_writer(self) -> None:  # تغلق كاتب الفيديو
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def _release_csv(self) -> None:  # تغلق ملف CSV
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def close(self) -> None:  # تحرّر الالتقاط والكاتب والملف (آمنة عند التكرار)
        """Release the capture, writer, and CSV handle. Safe to call twice."""
        self._release_writer()
        self._release_csv()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self) -> None:  # تحرّر الموارد عند إتلاف الكائن
        try:
            if getattr(self, "cap", None) is not None or getattr(self, "writer", None) is not None or getattr(self, "csv_file", None) is not None:
                self.close()
        except (OSError, RuntimeError, ValueError, cv2.error, AttributeError):
            logger.debug("processor cleanup failed", exc_info=True)


def enforce_directory_cap(  # تحذف الملفات القديمة حتى يصير الحجم ضمن الحد
    root: Path,
    *,
    max_bytes: int,
    max_age_seconds: float | None = None,
    protected: set[Path] | None = None,
) -> list[Path]:
    """Delete old files under ``root`` until the cap is met.

    ``.gitkeep``, hidden index files, protected paths, and files written in
    the last two minutes are left in place.
    """
    if not root.exists():
        return []
    protected_resolved = {path.resolve() for path in (protected or set())}
    now = time.time()
    files: list[tuple[float, int, Path]] = []
    total = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.name == ".gitkeep" or path.name.startswith("."):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        total += stat.st_size
        files.append((stat.st_mtime, stat.st_size, path))
    files.sort()
    removed: list[Path] = []
    for mtime, size, path in files:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in protected_resolved or now - mtime < _RETENTION_GRACE_SECONDS:
            continue
        too_old = max_age_seconds is not None and (now - mtime) > max_age_seconds
        if not too_old and total <= max_bytes:
            continue
        try:
            path.unlink()
        except OSError:
            logger.debug("could not delete %s during retention", path, exc_info=True)
            continue
        removed.append(path)
        total -= size
    return removed


def enforce_storage_limits(protected: set[Path] | None = None) -> list[Path]:  # تطبّق حدود التخزين على الرفع والإخراج والتقارير
    """Apply the configured caps to uploads, outputs, and reports."""
    kept = set(protected or set())
    removed: list[Path] = []
    for root, limit in (
        (UPLOADS_DIR, UPLOADS_MAX_BYTES),
        (OUTPUTS_DIR, OUTPUTS_MAX_BYTES),
        (REPORTS_DIR, REPORTS_MAX_BYTES),
    ):
        removed.extend(
            enforce_directory_cap(
                root,
                max_bytes=limit,
                max_age_seconds=STORAGE_MAX_AGE_SECONDS,
                protected=kept,
            )
        )
    return removed


def _empty_stats() -> dict:  # ترجع إحصاءات فارغة بكل المفاتيح
    return {
        "total_detections": 0,
        "unique_tracks": 0,
        "unique_counts": {},
        "frequency_counts": {},
        "direction_counts": {},
        "crossing_counts": {},
        "crossing_total": 0,
        "crossing_events": [],
        "timeline": [],
        "tracks": [],
        "people": 0,
        "vehicles": 0,
        "cars": 0,
        "motorcycles": 0,
        "buses": 0,
        "trucks": 0,
        "buses_trucks": 0,
        "bicycles": 0,
        "dogs": 0,
        "cats": 0,
        "device": "cpu",
        "heatmap_points": 0,
    }
