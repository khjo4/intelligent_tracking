"""Interactive laboratory for the classical image-processing techniques."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from config import IMAGE_UPLOAD_MAX_BYTES, UPLOADS_DIR
from modules.background_subtraction import BackgroundModels
from modules.contour_detection import draw_regions, find_regions
from modules.errors import VideoOpenError
from modules.image_filters import apply_filter
from modules.morphology import apply_morphology
from modules.optical_flow import farneback_visual, lucas_kanade_visual, to_gray
from modules.video_processor import (
    display_video_name,
    is_allowed_video_name,
    read_frame_at,
    read_frames,
    read_two_frames,
    read_upload_bounded,
    save_upload,
)
from ui.metrics_view import bgr_to_rgb
from ui.session_media import get_shared_video, remember_video, render_session_bar
from ui.theme import page_header


# _load_uploaded_image: بتقرأ الصورة المرفوعة وبتحولها لمصفوفة صورة
def _load_uploaded_image(uploaded) -> np.ndarray | None:
    try:
        data = read_upload_bounded(uploaded, IMAGE_UPLOAD_MAX_BYTES)
    except VideoOpenError as exc:
        st.error(str(exc))
        return None
    # منفك ترميز الصورة لصورة ملونة
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("تعذر قراءة الصورة")
        return None
    return image


# _safe_frame: بتجيب إطار من الفيديو بأمان، وإذا صار خطأ بتطلع رسالة
def _safe_frame(path: str, index: int = 0):
    try:
        return read_frame_at(path, index)
    except VideoOpenError as exc:
        st.error(str(exc))
        return None


# render: الدالة الرئيسية لمختبر المعالجة، فيها خمس تبويبات
def render(*, embedded: bool = False) -> None:
    if not embedded:
        page_header("تقنيات المعالجة", "مرشحات، شكل، خلفية، تدفق، ومحيطات")
    render_session_bar()

    image_file = st.file_uploader("صورة للمرشحات والعمليات الشكلية", type=["jpg", "jpeg", "png", "bmp", "webp"])
    video_file = st.file_uploader(
        "فيديو لطرح الخلفية والتدفق والمحيطات (أو استخدم فيديو التحليل المشترك)",
        type=["mp4", "avi", "mov"],
        key="dip_upload",
    )
    # إذا انرفع فيديو جديد منحفظه ومنشاركه مع باقي الصفحات
    if video_file is not None:
        file_id = getattr(video_file, "file_id", None)
        signature = ("dip", file_id) if file_id else ("dip", video_file.name, video_file.size)
        if signature != st.session_state.get("dip_sig"):
            try:
                if not is_allowed_video_name(video_file.name):
                    raise VideoOpenError("صيغة الفيديو غير مدعومة")
                path = save_upload(video_file, video_file.name, UPLOADS_DIR)
                remember_video(path)
                st.session_state.dip_sig = signature
                st.success("تم حفظ الفيديو ومشاركته مع التحليل والمقارنة")
            except (VideoOpenError, OSError) as exc:
                st.error(str(exc))

    video_path, dip_meta = get_shared_video()
    if video_path:
        if dip_meta is not None and getattr(dip_meta, "frame_count", 0):
            st.caption(f"{display_video_name(video_path)} — {int(dip_meta.frame_count)} إطار")
        else:
            st.caption(display_video_name(video_path))
    image = _load_uploaded_image(image_file) if image_file is not None else None

    # التبويبات الخمسة: المرشحات، الشكلية، طرح الخلفية، التدفق، المحيطات
    filters_tab, morph_tab, background_tab, flow_tab, contour_tab = st.tabs(
        ["المرشحات", "العمليات الشكلية", "طرح الخلفية", "التدفق البصري", "المحيطات"]
    )

    # المرشحات: غاوسي ووسيط وثنائي الجانب
    with filters_tab:
        st.caption("غاوسي (Gaussian) للتنعيم، وسيط (Median) للضوضاء، وثنائي الجانب (Bilateral) للحفاظ على الحواف.")
        # إذا ما في صورة منستخدم أول إطار من الفيديو
        if image is None and video_path:
            image = _safe_frame(video_path, 0)
        if image is None:
            st.info("ارفع صورة أو فيديو.")
        else:
            kind = st.selectbox(
                "المرشح",
                ["gaussian", "median", "bilateral"],
                format_func=lambda name: {
                    "gaussian": "غاوسي (Gaussian)",
                    "median": "وسيط (Median)",
                    "bilateral": "ثنائي الجانب (Bilateral)",
                }[name],
            )
            params = {
                "gaussian_ksize": st.slider("حجم النواة (Gaussian)", 1, 31, 5, 2),
                "gaussian_sigma": st.slider("سيجما (Gaussian)", 0.0, 10.0, 1.0, 0.5),
                "median_ksize": st.slider("حجم النواة (Median)", 3, 31, 5, 2),
                "bilateral_d": st.slider("قطر المرشح (Bilateral)", 1, 25, 9, 2),
                "bilateral_sigma_color": st.slider("سيجما اللون (Sigma Color)", 10.0, 200.0, 75.0, 5.0),
                "bilateral_sigma_space": st.slider("سيجما المسافة (Sigma Space)", 10.0, 200.0, 75.0, 5.0),
            }
            # منطبّق المرشح ومنعرض الصورة قبل وبعد
            filtered = apply_filter(image, kind, params)
            c1, c2 = st.columns(2)
            c1.image(bgr_to_rgb(image), caption="الأصل", width='stretch')
            c2.image(bgr_to_rgb(filtered), caption="بعد المرشح", width='stretch')

    # العمليات الشكلية: تآكل وتمدد وفتح وإغلاق
    with morph_tab:
        st.caption("تآكل، تمدد، فتح، وإغلاق.")
        source = image
        if source is None and video_path:
            source = _safe_frame(video_path, 0)
        if source is None:
            st.info("ارفع صورة أو فيديو.")
        else:
            # منحوّل الصورة لرمادي وبعدين لأبيض وأسود حسب العتبة
            gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            threshold = st.slider("عتبة التحويل إلى صورة ثنائية", 0, 255, 127)
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
            operation = st.selectbox("العملية", ["erode", "dilate", "open", "close"],
                                     format_func=lambda n: {"erode": "تآكل", "dilate": "تمدد", "open": "فتح", "close": "إغلاق"}[n])
            size = st.slider("حجم العنصر البنائي", 1, 21, 5, 2)
            result = apply_morphology(binary, operation, size)
            # منعد البكسلات البيضا قبل وبعد العملية
            before = int(np.count_nonzero(binary))
            after = int(np.count_nonzero(result))
            c1, c2 = st.columns(2)
            c1.image(binary, caption=f"ثنائي — بكسل أبيض: {before}", width='stretch')
            c2.image(result, caption=f"بعد العملية — بكسل أبيض: {after}", width='stretch')

    # طرح الخلفية: MOG2 وKNN
    with background_tab:
        st.caption("خليط غاوسي (MOG2) وأقرب الجيران (KNN) يحددان البكسلات المتحركة، من غير تصنيف الجسم.")
        if not video_path:
            st.info("طرح الخلفية يحتاج فيديو.")
        else:
            count = st.slider("عدد الإطارات", 10, 80, 30, key="bg_frames")
            history = st.slider("طول التاريخ", 10, 200, 40, key="bg_hist")
            if st.button("تشغيل طرح الخلفية (MOG2) و (KNN)"):
                frames = read_frames(video_path, count)
                models = BackgroundModels(history=history, var_threshold=16, detect_shadows=True)
                mog2 = knn = None
                # كل إطار بيعلّم النموذجين الخلفية، ومنآخد قناع آخر إطار
                for frame in frames:
                    mog2, knn = models.apply_both(frame, threshold=200)
                st.session_state.bg_preview = {
                    "frame": frames[-1],
                    "mog2": mog2,
                    "knn": knn,
                    "mog2_pixels": int(np.count_nonzero(mog2)),
                    "knn_pixels": int(np.count_nonzero(knn)),
                    "used": len(frames),
                }
            preview = st.session_state.get("bg_preview")
            if preview:
                st.caption(f"{preview['used']} إطار")
                c1, c2, c3 = st.columns(3)
                c1.image(bgr_to_rgb(preview["frame"]), caption="الإطار الأخير", width='stretch')
                c2.image(preview["mog2"], caption=f"MOG2 — {preview['mog2_pixels']} بكسل", width='stretch')
                c3.image(preview["knn"], caption=f"KNN — {preview['knn_pixels']} بكسل", width='stretch')
                # الفرق بين القناعين
                difference = cv2.absdiff(preview["mog2"], preview["knn"])
                st.image(difference, caption=f"الفرق المطلق بين القناعين — {int(np.count_nonzero(difference))} بكسل مختلف", width='stretch')

    # التدفق البصري: Lucas-Kanade وFarneback
    with flow_tab:
        st.caption(
            "Lucas-Kanade لنقاط محددة، و Farneback لكل بكسل. "
            "التدفق يحتاج إطارين متتاليين: تختار رقم البداية والنظام يأخذ الإطار التالي تلقائياً."
        )
        if not video_path:
            st.info("ارفع فيديو أعلاه لاستخدام التدفق البصري.")
        else:
            frame_count = int(getattr(dip_meta, "frame_count", 0) or 0)
            if frame_count < 2:
                # Some codecs report 0; still allow choosing a start index.
                maximum = 5000
                st.caption("عدد الإطارات غير مؤكد من الملف؛ جرّبي أرقاماً صغيرة مثل 0 أو 10.")
            else:
                maximum = max(0, frame_count - 2)
            index = st.number_input(
                "رقم الإطار",
                min_value=0,
                max_value=int(maximum),
                value=0,
                step=1,
                key="flow_frame_index",
                help="سيُستخدم هذا الإطار والإطار الذي يليه مباشرة.",
            )
            st.caption(f"سيُحسب التدفق بين الإطار {int(index)} والإطار {int(index) + 1}.")
            if st.button("مقارنة طريقتي التدفق", key="flow_run"):
                try:
                    # التدفق بيحتاج إطارين ورا بعض
                    first, second = read_two_frames(video_path, int(index))
                except VideoOpenError as exc:
                    st.error(str(exc))
                else:
                    prev = to_gray(first)
                    gray = to_gray(second)
                    # Farneback لكل بكسل، وLucas-Kanade لنقاط محددة
                    farne_vis, flow = farneback_visual(prev, gray)
                    luke_vis, vectors = lucas_kanade_visual(second, prev, gray)
                    # متوسط مقدار الحركة
                    magnitude = float(np.mean(np.linalg.norm(flow, axis=2)))
                    st.session_state.flow_preview = {
                        "first": first,
                        "second": second,
                        "farneback": farne_vis,
                        "luke": luke_vis,
                        "mean_mag": magnitude,
                        "vectors": len(vectors),
                        "index": int(index),
                    }
            preview = st.session_state.get("flow_preview")
            if preview:
                c1, c2, c3, c4 = st.columns(4)
                start = preview.get("index", 0)
                c1.image(
                    bgr_to_rgb(preview["first"]),
                    caption=f"إطار {start}",
                    width='stretch',
                )
                c2.image(
                    bgr_to_rgb(preview["second"]),
                    caption=f"إطار {start + 1}",
                    width='stretch',
                )
                c3.image(
                    bgr_to_rgb(preview["farneback"]),
                    caption=f"Farneback — متوسط المقدار {preview['mean_mag']:.2f}",
                    width='stretch',
                )
                c4.image(
                    bgr_to_rgb(preview["luke"]),
                    caption=f"Lucas-Kanade — متجهات {preview['vectors']}",
                    width='stretch',
                )

    # المحيطات: منطلّع حدود المناطق المتحركة
    with contour_tab:
        st.caption("حدود المناطق المتحركة بعد حذف المساحات الصغيرة.")
        if not video_path:
            st.info("يلزم فيديو.")
        else:
            count = st.slider("إطارات تعلم الخلفية", 8, 60, 20, key="contour_frames")
            minimum = st.slider("أقل مساحة", 50, 8000, 400, step=50, key="contour_area")
            if st.button("استخراج المناطق المتحركة"):
                frames = read_frames(video_path, count)
                models = BackgroundModels(history=max(10, count), detect_shadows=True)
                mask = None
                # منتعلم الخلفية بـ MOG2، بعدين عملية فتح لتنظيف القناع
                for frame in frames:
                    mask = models.apply(frame, "MOG2", threshold=200)
                mask = apply_morphology(mask, "open", 3)
                # منحذف المناطق الصغيرة ومنرسم مربعات حوالين الباقي
                regions = find_regions(mask, minimum)
                drawn = draw_regions(frames[-1], regions)
                st.session_state.contour_preview = {
                    "frame": frames[-1],
                    "mask": mask,
                    "drawn": drawn,
                    "count": len(regions),
                }
            preview = st.session_state.get("contour_preview")
            if preview:
                st.caption(f"عدد المناطق بعد الترشيح: {preview['count']}")
                c1, c2, c3 = st.columns(3)
                c1.image(bgr_to_rgb(preview["frame"]), caption="الإطار", width='stretch')
                c2.image(preview["mask"], caption="القناع بعد الفتح", width='stretch')
                c3.image(bgr_to_rgb(preview["drawn"]), caption="مربعات الحركة", width='stretch')
