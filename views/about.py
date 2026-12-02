"""Short course-project description and references."""

from __future__ import annotations

import streamlit as st

from modules.system_info import collect_runtime_info
from ui.theme import page_header


def render() -> None:
    page_header("حول المشروع")
    st.markdown(
        """
        <div class="rtl-block" dir="rtl" style="direction:rtl;text-align:right;width:100%;">
            <p>
                يكشف المشروع الأجسام في الفيديو باستخدام YOLO، ويتتبعها باستخدام ByteTrack،
                ويعرض طرق المعالجة التقليدية: المرشحات، العمليات الشكلية، طرح الخلفية،
                التدفق البصري، والمحيطات.
            </p>
            <h3>المراجع</h3>
            <ul>
                <li>Lucas and Kanade (1981)، تسجيل الصور والتدفق المتناثر.</li>
                <li>Zivkovic (2004)، طرح الخلفية بنموذج MOG2.</li>
                <li>Farnebäck (2003)، التدفق البصري الكثيف.</li>
                <li>Zhang et al. (2022)، ByteTrack.</li>
                <li>Ultralytics YOLO11، مدرب على فئات COCO.</li>
            </ul>
            <h3>ملاحظات</h3>
            <ul>
                <li>التشغيل على المعالج، من غير بطاقة رسوميات.</li>
                <li>سرعة كم/س تقدير، وتحتاج قيمة متر لكل بكسل.</li>
                <li>نصوص المربعات داخل الإطار بالإنجليزية.</li>
            </ul>
            <h3>إصدارات المكتبات</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(
        [{"المكتبة": name, "الإصدار": version} for name, version in collect_runtime_info().items()],
        use_container_width=True,
        hide_index=True,
    )
