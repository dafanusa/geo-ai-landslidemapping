"""Entry point utama aplikasi web Streamlit 'Deteksi Longsor U-Net'."""

from __future__ import annotations

import streamlit as st

from core.config import APP_TITLE, BASE_DIR
from core.ui import inject_minimal_css, render_footer

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":material/landslide:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_minimal_css()

brand_logo_path = BASE_DIR / "assets" / "brand_navbar.svg"
if brand_logo_path.is_file():
    st.logo(str(brand_logo_path), size="large")

# Definisi halaman navigasi multi-page
pg_beranda = st.Page("pages/1_beranda.py", title="Beranda", default=True)
pg_deteksi = st.Page("pages/2_deteksi.py", title="Deteksi")
pg_peta = st.Page("pages/4_peta_interaktif.py", title="Peta Interaktif")
pg_galeri = st.Page("pages/5_galeri_sampel.py", title="Galeri")
pg_evaluasi = st.Page("pages/6_evaluasi_model.py", title="Evaluasi Model")
pg_tentang = st.Page("pages/7_tentang.py", title="Tentang")

st.session_state["_pages"] = {
    "beranda": pg_beranda,
    "deteksi": pg_deteksi,
    "peta": pg_peta,
    "galeri": pg_galeri,
    "evaluasi": pg_evaluasi,
    "tentang": pg_tentang,
}

nav = st.navigation(list(st.session_state["_pages"].values()), position="top")
# Render footer di luar konten agar tetap tersedia ketika halaman memanggil st.stop().
content = st.container(key="site-content")
render_footer()
with content:
    nav.run()
