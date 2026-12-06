"""Entry point utama aplikasi web Streamlit 'Deteksi Longsor U-Net'."""

from __future__ import annotations

import streamlit as st

from core.config import APP_SUBTITLE, APP_TITLE, PALETTE
from core.ui import inject_minimal_css

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_minimal_css()

# Definisi halaman navigasi multi-page
pg_beranda = st.Page("pages/1_beranda.py", title="Beranda", icon=":material/home:", default=True)
pg_deteksi = st.Page("pages/2_deteksi_tunggal.py", title="Deteksi Tunggal", icon=":material/image_search:")
pg_batch = st.Page("pages/3_batch_upload.py", title="Batch Upload", icon=":material/layers:")
pg_peta = st.Page("pages/4_peta_interaktif.py", title="Peta Interaktif", icon=":material/map:")
pg_galeri = st.Page("pages/5_galeri_sampel.py", title="Galeri Sampel", icon=":material/photo_library:")
pg_evaluasi = st.Page("pages/6_evaluasi_model.py", title="Evaluasi Model", icon=":material/monitoring:")
pg_tentang = st.Page("pages/7_tentang.py", title="Tentang", icon=":material/info:")

st.session_state["_pages"] = {
    "beranda": pg_beranda,
    "deteksi": pg_deteksi,
    "batch": pg_batch,
    "peta": pg_peta,
    "galeri": pg_galeri,
    "evaluasi": pg_evaluasi,
    "tentang": pg_tentang,
}

with st.sidebar:
    st.markdown(
        f"""
        <div style="
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(6px);
            border-radius: 12px;
            padding: 14px 15px;
            margin-bottom: 10px;
            border: 1px solid rgba(147, 197, 253, 0.26);
            box-shadow: 0 4px 12px rgba(9, 17, 46, 0.25);
        ">
            <div style="
                display:inline-block;
                font-size:0.64rem;
                font-weight:700;
                letter-spacing:0.08em;
                text-transform:uppercase;
                color:#93C5FD;
                margin-bottom:4px;
            ">U-Net Segmentation</div>
            <div style="font-size:1.05rem;font-weight:700;color:#FFFFFF;line-height:1.25;">
                {APP_TITLE}
            </div>
            <div style="font-size:0.74rem;color:#CBD5E1;margin-top:4px;line-height:1.35;">
                {APP_SUBTITLE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

nav = st.navigation(
    {
        "Utama": [pg_beranda, pg_deteksi, pg_batch, pg_peta],
        "Eksplorasi & Model": [pg_galeri, pg_evaluasi, pg_tentang],
    }
)
nav.run()
