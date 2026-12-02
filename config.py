"""Project configuration, COCO labels, and filesystem layout."""

from __future__ import annotations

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
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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

# Optional demo clip from Intel's public sample-videos repository.
SAMPLE_TRAFFIC_URL = (
    "https://github.com/intel-iot-devkit/sample-videos/raw/master/"
    "person-bicycle-car-detection.mp4"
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
