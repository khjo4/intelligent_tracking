"""Classical image processing and algorithm comparison in one lab."""

from __future__ import annotations

import streamlit as st

from ui.theme import page_header
from views.comparison import render as render_comparison
from views.image_processing import render as render_processing


# render: بتعرض صفحة المختبر بتبويبين: تقنيات المعالجة ومقارنة الخوارزميات
def render() -> None:
    page_header("مختبر المعالجة", "تقنيات المعالجة التقليدية ومقارنة الخوارزميات")
    processing_tab, comparison_tab = st.tabs(["تقنيات المعالجة", "مقارنة الخوارزميات"])
    # embedded=True يعني الصفحة جوا المختبر، فما منعيد عرض عنوانها
    with processing_tab:
        render_processing(embedded=True)
    with comparison_tab:
        render_comparison(embedded=True)
