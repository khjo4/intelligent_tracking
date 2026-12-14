"""Measured comparison between classical motion cues and YOLO."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.comparison import compare_methods
from modules.detector import get_detector
from modules.errors import AppError, ModelLoadError, VideoOpenError
from modules.report_generator import preview_image
from modules.video_processor import read_frames
from ui.metrics_view import bgr_to_rgb
from ui.session_media import get_shared_video, render_session_bar
from ui.theme import page_header


# render: الدالة الرئيسية، بتقارن سرعة MOG2 وKNN والمحيطات وYOLO على نفس الإطارات
def render(*, embedded: bool = False) -> None:
    if not embedded:
        page_header("مقارنة الخوارزميات", "قياس السرعة على نفس الإطارات")
    render_session_bar(need_video=True)
    # منجيب الفيديو المشترك، وإذا ما في فيديو منوقف
    video_path, _meta = get_shared_video()
    if not video_path:
        st.info("ارفع فيديو من صفحة التحليل أو من تبويب تقنيات المعالجة أولاً.")
        return
    # عدد الإطارات اللي منقيس عليها، وأصغر مساحة للمحيط
    count = st.slider("عدد إطارات العينة", min_value=8, max_value=60, value=24)
    min_area = st.slider("أقل مساحة لمحيط المقارنة", 100, 5000, 500, step=50)
    st.caption("الإطارات الأولى لتجهيز نموذج الخلفية ولا تدخل في حساب السرعة.")
    # لما ينكبس زر التشغيل: منقرأ الإطارات ومنجهّز YOLO بنفس إعدادات المستخدم
    if st.button("تشغيل المقارنة"):
        try:
            frames = read_frames(video_path, count)
            settings = st.session_state.settings
            detector = get_detector(settings.get("model_path", "yolo11n.pt"))

            # دالة الكشف بـ YOLO اللي منمررها للمقارنة
            def detect_fn(frame):
                return detector.detect(
                    frame,
                    conf=float(settings.get("conf", 0.35)),
                    iou=float(settings.get("iou", 0.45)),
                    class_names=None if settings.get("all_classes") else list(settings.get("classes") or []),
                    imgsz=int(settings.get("imgsz", 640)),
                    prefer_gpu=bool(settings.get("prefer_gpu", False)),
                )

            with st.spinner("جاري قياس MOG2 و KNN والمحيطات و YOLO..."):
                # هون بيصير القياس الفعلي لكل الطرق
                measured = compare_methods(frames, detect_fn, min_area=float(min_area))
            for key, image in list(measured["images"].items()):
                measured["images"][key] = preview_image(image)
            # منحفظ النتيجة بالجلسة
            st.session_state.comparison = measured
        except (VideoOpenError, ModelLoadError, AppError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"تعذر إكمال المقارنة: {exc}")

    measured = st.session_state.get("comparison")
    if not measured:
        _explain()
        return
    st.subheader("السرعة المقاسة")
    st.caption(
        f"دقة الإطارات {measured['width']}×{measured['height']}، "
        f"العينة {measured['frame_count']} إطاراً، التسخين {measured['warmup_frames']}، "
        f"والإطارات الداخلة في السرعة {measured['timed_frames']}."
    )
    # جدول السرعة: متوسط الميلي ثانية والإطارات بالثانية لكل طريقة
    rows = []
    for name, stats in measured["methods"].items():
        rows.append(
            {
                "الطريقة": name,
                "متوسط الميلي ثانية": round(stats["mean_ms"], 2),
                "إطار/ث": round(stats["fps"], 2),
                "إطارات القياس": stats["timed_frames"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
    # عدد بكسلات الحركة بكل قناع، وعدد المحيطات واكتشافات YOLO
    pixels = measured["foreground_pixels"]
    st.write(
        f"بكسلات المقدمة في آخر قناع: MOG2 = {pixels['MOG2']}، KNN = {pixels['KNN']}، "
        f"مناطق المحيطات = {measured['contour_count']}، اكتشافات YOLO في آخر إطار = {measured['yolo_count']}."
    )
    if measured.get("yolo_error"):
        st.error(f"تعذر كشف YOLO أثناء تجهيز الصورة: {measured['yolo_error']}")
    # الصور: الأصلي، وقناع MOG2، وقناع KNN، والمحيطات، وكشف YOLO
    images = measured["images"]
    c1, c2 = st.columns(2)
    c1.image(bgr_to_rgb(images["original"]), caption="الإطار الأصلي", width='stretch')
    c2.image(images["mog2"], caption="قناع MOG2", width='stretch')
    c3, c4 = st.columns(2)
    c3.image(images["knn"], caption="قناع KNN", width='stretch')
    c4.image(bgr_to_rgb(images["contours"]), caption="كشف الحركة بالمحيطات", width='stretch')
    st.image(bgr_to_rgb(images["yolo"]), caption="كشف YOLO على الإطار نفسه", width='stretch')
    _explain()


# _explain: بتكتب الفكرة: طرح الخلفية بيحدد مكان الحركة، وYOLO بيحدد نوع الجسم
def _explain() -> None:
    st.caption("طرح الخلفية يحدد مكان الحركة. YOLO يحدد نوع الجسم. الرقم الظاهر ناتج القياس.")
