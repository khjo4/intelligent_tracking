"""Project configuration, COCO labels, and filesystem layout."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIDEOS_DIR = OUTPUTS_DIR / "videos"
CSV_DIR = OUTPUTS_DIR / "csv"
FRAMES_DIR = OUTPUTS_DIR / "frames"
HEATMAPS_DIR = OUTPUTS_DIR / "heatmaps"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_MODEL_PATH = str(MODELS_DIR / "yolo11n.pt")
# Official YOLO11 detection checkpoints. Anything else is rejected so the UI
# cannot point YOLO at an arbitrary pickle on disk.
ALLOWED_MODEL_NAMES: tuple[str, ...] = (
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
)
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_UPLOAD_MAX_BYTES = 32 * 1024 * 1024


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment, otherwise use ``default``."""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        return default
    return value if value > 0 else default


# Retention caps are configurable so long runs do not fill the disk.
# Files currently held by a processor are never deleted to satisfy a cap.
UPLOADS_MAX_BYTES = _env_int("IT_UPLOADS_MAX_BYTES", 1024 ** 3)
OUTPUTS_MAX_BYTES = _env_int("IT_OUTPUTS_MAX_BYTES", 2 * 1024 ** 3)
REPORTS_MAX_BYTES = _env_int("IT_REPORTS_MAX_BYTES", 512 * 1024 ** 2)
STORAGE_MAX_AGE_SECONDS = _env_int("IT_STORAGE_MAX_AGE_DAYS", 14) * 24 * 60 * 60
JOB_IDLE_TTL_SECONDS = _env_int("IT_JOB_IDLE_TTL_SECONDS", 900)

# Official Ultralytics / COCO class order used by YOLO11 detection models.
COCO_CLASS_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

CLASS_NAMES_AR: dict[str, str] = {
    "person": "شخص",
    "bicycle": "دراجة هوائية",
    "car": "سيارة",
    "motorcycle": "دراجة نارية",
    "airplane": "طائرة",
    "bus": "حافلة",
    "train": "قطار",
    "truck": "شاحنة",
    "boat": "قارب",
    "traffic light": "إشارة مرور",
    "fire hydrant": "صنبور حريق",
    "stop sign": "إشارة قف",
    "parking meter": "عداد مواقف",
    "bench": "مقعد",
    "bird": "طائر",
    "cat": "قطة",
    "dog": "كلب",
    "horse": "حصان",
    "sheep": "خروف",
    "cow": "بقرة",
    "elephant": "فيل",
    "bear": "دب",
    "zebra": "حمار وحشي",
    "giraffe": "زرافة",
    "backpack": "حقيبة ظهر",
    "umbrella": "مظلة",
    "handbag": "حقيبة يد",
    "tie": "ربطة عنق",
    "suitcase": "حقيبة سفر",
    "frisbee": "قرص طائر",
    "skis": "زلاجات",
    "snowboard": "لوح تزلج",
    "sports ball": "كرة",
    "kite": "طائرة ورقية",
    "baseball bat": "مضرب بيسبول",
    "baseball glove": "قفاز بيسبول",
    "skateboard": "لوح تزلج بعجلات",
    "surfboard": "لوح ركوب أمواج",
    "tennis racket": "مضرب تنس",
    "bottle": "زجاجة",
    "wine glass": "كأس",
    "cup": "كوب",
    "fork": "شوكة",
    "knife": "سكين",
    "spoon": "ملعقة",
    "bowl": "وعاء",
    "banana": "موز",
    "apple": "تفاحة",
    "sandwich": "شطيرة",
    "orange": "برتقالة",
    "broccoli": "بروكلي",
    "carrot": "جزر",
    "hot dog": "هوت دوغ",
    "pizza": "بيتزا",
    "donut": "دونات",
    "cake": "كعكة",
    "chair": "كرسي",
    "couch": "أريكة",
    "potted plant": "نبتة",
    "bed": "سرير",
    "dining table": "طاولة طعام",
    "toilet": "مرحاض",
    "tv": "تلفاز",
    "laptop": "حاسوب محمول",
    "mouse": "فأرة",
    "remote": "جهاز تحكم",
    "keyboard": "لوحة مفاتيح",
    "cell phone": "هاتف",
    "microwave": "ميكروويف",
    "oven": "فرن",
    "toaster": "محمصة",
    "sink": "حوض",
    "refrigerator": "ثلاجة",
    "book": "كتاب",
    "clock": "ساعة",
    "vase": "مزهرية",
    "scissors": "مقص",
    "teddy bear": "دمية دب",
    "hair drier": "مجفف شعر",
    "toothbrush": "فرشاة أسنان",
}

DEFAULT_CLASS_SELECTION = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat",
]

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}

# ByteTrack must see a track for this many updates before it emits an id.
MIN_CONSECUTIVE_FRAMES = 3
# A track joins the unique counts only after this many observations.
MIN_TRACK_OBSERVATIONS = 5

DIRECTION_AR = {
    "left": "يسار",
    "right": "يمين",
    "up": "أعلى",
    "down": "أسفل",
    "stationary": "ثابت",
    "unknown": "غير محدد",
}

DETECTION_CSV_FIELDS = [
    "frame",
    "time_sec",
    "track_id",
    "class_name",
    "class_name_ar",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "direction",
    "direction_ar",
    "speed_px_s",
    "speed_kmh_est",
]

# Eye-level street clip (pedestrians, cars, a bicycle) from a Pexels video,
# re-encoded and pinned to a commit. The old Intel parking clip is top-down
# and gives poor COCO detections.
SAMPLE_TRAFFIC_URL = (
    "https://github.com/aparsoft/yolo-streamlit-detection-tracking/raw/"
    "9881d53e80abcbc84cf69c6dd41c67e054f94a50/"
    "videos/pedestrians_summer_street.mp4"
)
SAMPLE_TRAFFIC_PATH = ASSETS_DIR / "sample_traffic.mp4"


def ensure_dirs() -> None:
    """Create the folders used for uploads, outputs, and reports."""
    for path in (
        UPLOADS_DIR,
        VIDEOS_DIR,
        CSV_DIR,
        FRAMES_DIR,
        HEATMAPS_DIR,
        REPORTS_DIR,
        ASSETS_DIR,
        MODELS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def arabic_name(class_name: str | None) -> str:
    """Return the Arabic label for a COCO class name."""
    if not class_name:
        return "غير معروف"
    key = str(class_name).strip().lower()
    return CLASS_NAMES_AR.get(key, str(class_name))


def direction_label(direction: str | None) -> str:
    """Return the Arabic label for a movement or crossing direction."""
    if not direction:
        return DIRECTION_AR["unknown"]
    return DIRECTION_AR.get(str(direction), str(direction))


def default_settings() -> dict:
    """Return a fresh, JSON-friendly settings dictionary."""
    return {
        "model_path": DEFAULT_MODEL_PATH,
        "conf": 0.35,
        "iou": 0.45,
        "imgsz": 640,
        "classes": list(DEFAULT_CLASS_SELECTION),
        "all_classes": False,
        "prefer_gpu": False,
        "show_trajectories": True,
        "show_ids": True,
        "show_conf": True,
        "show_heatmap": False,
        "show_bg": False,
        "bg_method": "MOG2",
        "bg_history": 400,
        "bg_var_threshold": 16.0,
        "detect_shadows": True,
        "show_contours": False,
        "min_contour_area": 500,
        "morph_op": "none",
        "morph_ksize": 5,
        "mask_threshold": 200,
        "filter_name": "none",
        "filter_before_detect": False,
        "preview_filter": False,
        "gaussian_ksize": 5,
        "gaussian_sigma": 1.0,
        "median_ksize": 5,
        "bilateral_d": 9,
        "bilateral_sigma_color": 75.0,
        "bilateral_sigma_space": 75.0,
        "show_flow": False,
        "flow_method": "farneback",
        "line_enabled": True,
        "line_x1": 0.08,
        "line_y1": 0.55,
        "line_x2": 0.92,
        "line_y2": 0.55,
        "speed_enabled": False,
        "meters_per_pixel": 0.0,
        "frame_stride": 1,
        "lost_track_buffer": 30,
        "chunk_size": 3,
    }
