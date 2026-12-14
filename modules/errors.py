"""Application errors with messages suitable for the user interface."""


class AppError(Exception):  # الخطأ الأساسي للأخطاء المتوقعة
    """Base error for expected, user-facing failures."""


class VideoOpenError(AppError):  # تعذّر فتح الفيديو أو فك ترميزه
    """Raised when a video file cannot be opened or decoded."""


class ModelLoadError(AppError):  # تعذّر تحميل نموذج الكشف
    """Raised when the detection model cannot be loaded."""


class ModelPathError(AppError):  # مسار النموذج خارج المجلد المسموح
    """Raised when a model path is outside the allowed model directory."""


class CameraError(AppError):  # تعذّر استخدام الكاميرا
    """Raised when a webcam or IP camera cannot be used."""


class ExportError(AppError):  # تعذّرت كتابة التقرير أو ملف CSV
    """Raised when a report or CSV file cannot be written."""
