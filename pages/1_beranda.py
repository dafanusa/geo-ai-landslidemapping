"""Halaman 1: Beranda — landing page bergaya GeoAI modern dengan visual longsor, fitur utama, metrik, dan disclaimer."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from core.config import (
    APP_SUBTITLE,
    APP_TITLE,
    BASE_DIR,
    IMG_SIZE,
    MODEL_FILENAME,
    PALETTE,
    TRAINING_DATASET_INFO,
    get_active_data_root,
    get_metrics_csv_path,
    get_region_dirs,
)
from core.inference import create_overlay_image
from core.metrics import load_eval_metrics
from core.ui import (
    render_disclaimer,
    render_metric_card,
    render_step_card,
)


@st.cache_data(show_spinner=False)
def _load_showcase_pairs() -> list[dict[str, object]]:
    """Muat sepasang contoh citra asli dan overlay ground-truth longsor dari sample_data/Dataset."""
    data_root, _ = get_active_data_root()
    if data_root is None:
        return []

    targets = [
        ("Lombok", "Lombok175.tif", "Lereng Perbukitan Lombok"),
        ("Palu", "Palu0256.tif", "Kawasan Perbukitan Palu"),
    ]
    pairs: list[dict[str, object]] = []
    for region, fname, caption_title in targets:
        dirs = get_region_dirs(data_root, region)
        img_dir = dirs.get("img")
        mask_dir = dirs.get("mask")
        if img_dir is None or mask_dir is None:
            continue
        img_path = img_dir / fname
        mask_path = mask_dir / fname
        if not (img_path.is_file() and mask_path.is_file()):
            # Fallback ambil berkas pertama jika nama spesifik tidak ada
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"})
            if not imgs:
                continue
            img_path = imgs[0]
            mask_path = mask_dir / img_path.name
            if not mask_path.is_file():
                continue

        with Image.open(img_path) as im_orig:
            rgb = im_orig.convert("RGB")
        with Image.open(mask_path) as m_orig:
            m_arr = np.asarray(m_orig.convert("L"))
        thr_true = 127.5 if float(m_arr.max()) > 1.0 else 0.5
        mask_bin = (m_arr > thr_true).astype(np.uint8)
        overlay = create_overlay_image(rgb, mask_bin, alpha=0.48)
        pct = float(mask_bin.mean() * 100.0)

        buf_orig = io.BytesIO()
        rgb.save(buf_orig, format="PNG")
        buf_ov = io.BytesIO()
        overlay.save(buf_ov, format="PNG")
        pairs.append(
            {
                "region": region,
                "filename": img_path.name,
                "title": caption_title,
                "pct": pct,
                "orig_png": buf_orig.getvalue(),
                "overlay_png": buf_ov.getvalue(),
            }
        )
    return pairs


# ==============================================================================
# HERO SECTION (Split Layout: Narasi + CTA di kiri, Visual Longsor GeoAI di kanan)
# ==============================================================================
hero_col_left, hero_col_right = st.columns([1.12, 1.0], gap="large")

with hero_col_left:
    st.markdown(
        f"""
        <div class="navy-hero-card" style="
            background:
                radial-gradient(circle at 90% 15%, rgba(96, 165, 250, 0.28) 0%, rgba(96, 165, 250, 0) 48%),
                linear-gradient(135deg, #0B1437 0%, #172554 54%, #1E40AF 100%);
            border-radius: 16px;
            padding: 28px 28px 25px 28px;
            border: 1px solid rgba(147, 197, 253, 0.26);
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.16);
        ">
            <div style="
                display:inline-block;
                font-size:0.70rem;
                font-weight:700;
                letter-spacing:0.08em;
                text-transform:uppercase;
                color:#DBEAFE;
                background-color:rgba(255,255,255,0.12);
                border:1px solid rgba(191,219,254,0.32);
                padding:4px 12px;
                border-radius:999px;
                margin-bottom:12px;
            ">Platform Pemetaan Longsor • {IMG_SIZE}×{IMG_SIZE} U-Net</div>
            <div class="navy-hero-title" role="heading" aria-level="1" style="
                font-size:2.0rem;
                font-weight:700;
                color:#FFFFFF !important;
                line-height:1.18;
                margin:0 0 11px 0;
                letter-spacing:-0.02em;
            ">{APP_TITLE}</div>
            <p style="
                font-size:0.94rem;
                color:#E2E8F0;
                line-height:1.60;
                margin:0 0 18px 0;
            ">
                {APP_SUBTITLE}. Sistem ini memetakan indikasi area longsor dari citra satelit/udara RGB
                menggunakan arsitektur <strong>UNet_Landslide</strong> (<span class="hero-code-chip">{MODEL_FILENAME}</span>)
                yang dilatih pada dataset CAS <strong>Lombok</strong> ({TRAINING_DATASET_INFO['lombok_pairs']} pasang)
                dan <strong>Palu</strong> ({TRAINING_DATASET_INFO['palu_pairs']} pasang), dilengkapi cek
                georeferensi otomatis serta analisis terrain DEMNAS.
            </p>
            <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;">
                <div style="font-size:0.75rem;font-weight:600;color:#EFF6FF;background:rgba(59,130,246,0.26);border:1px solid rgba(147,197,253,0.35);padding:6px 11px;border-radius:9px;text-align:center;">Segmentasi U-Net RGB</div>
                <div style="font-size:0.75rem;font-weight:600;color:#EFF6FF;background:rgba(59,130,246,0.26);border:1px solid rgba(147,197,253,0.35);padding:6px 11px;border-radius:9px;text-align:center;">Cek Georef Otomatis</div>
                <div style="font-size:0.75rem;font-weight:600;color:#EFF6FF;background:rgba(59,130,246,0.26);border:1px solid rgba(147,197,253,0.35);padding:6px 11px;border-radius:9px;text-align:center;">Terrain &amp; Kontur DEMNAS</div>
                <div style="font-size:0.75rem;font-weight:600;color:#EFF6FF;background:rgba(59,130,246,0.26);border:1px solid rgba(147,197,253,0.35);padding:6px 11px;border-radius:9px;text-align:center;">Ekspor GeoJSON / SHP / PDF</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    c_btn1, c_btn2, c_btn3 = st.columns(3, gap="small")
    with c_btn1:
        if st.button("Mulai Deteksi", type="primary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["deteksi"])
    with c_btn2:
        if st.button("Peta Interaktif", type="secondary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["peta"])
    with c_btn3:
        if st.button("Batch Upload", type="secondary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["batch"])

with hero_col_right:
    hero_img_path = BASE_DIR / "assets" / "hero_longsor.jpg"
    with st.container(border=True):
        if hero_img_path.is_file():
            st.image(str(hero_img_path), width="stretch")
        st.markdown(
            f"""
            <div style="padding:4px 4px 2px 4px;">
                <div style="font-size:0.88rem;font-weight:600;color:{PALETTE['navy_dark']};">
                    Visualisasi Pemetaan Longsor &amp; Kontur Lereng
                </div>
                <div style="font-size:0.78rem;color:{PALETTE['text_secondary']};margin-top:3px;line-height:1.45;">
                    Ilustrasi batas segmentasi area longsor (merah) berpadu dengan garis kontur elevasi medan
                    untuk mendukung interpretasi geospasial pada Peta Interaktif.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.25rem;'></div>", unsafe_allow_html=True)
    k1, k2, k3 = st.columns(3, gap="small")
    with k1:
        st.markdown(
            f"""
            <div class="hero-mini-kpi">
                <div class="hero-mini-kpi-val">{TRAINING_DATASET_INFO['lombok_pairs']}</div>
                <div class="hero-mini-kpi-lbl">Pasang Citra Lombok</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="hero-mini-kpi">
                <div class="hero-mini-kpi-val">{TRAINING_DATASET_INFO['palu_pairs']}</div>
                <div class="hero-mini-kpi-lbl">Pasang Citra Palu</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="hero-mini-kpi">
                <div class="hero-mini-kpi-val">{IMG_SIZE}×{IMG_SIZE}</div>
                <div class="hero-mini-kpi-lbl">Input U-Net (RGB)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# CONTOH VISUALISASI NYATA DATASET LONGSOR (LOMBOK & PALU)
# ==============================================================================
showcase_pairs = _load_showcase_pairs()
if showcase_pairs:
    st.subheader("Contoh Visualisasi Area Longsor pada Dataset CAS")
    st.caption(
        "Cuplikan citra satelit asli beserta sorotan mask ground-truth area longsor dari wilayah studi Lombok dan Palu."
    )
    sc_cols = st.columns(len(showcase_pairs), gap="medium")
    for col, pair in zip(sc_cols, showcase_pairs):
        with col:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <span style="font-weight:600;font-size:0.93rem;color:{PALETTE['navy_dark']};">
                            {pair['title']}
                        </span>
                        <span style="font-size:0.74rem;font-weight:600;color:{PALETTE['accent']};
                            background:{PALETTE['accent_light']};padding:2px 9px;border-radius:999px;">
                            {pair['region']} • {pair['pct']:.2f}% longsor
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                ic1, ic2 = st.columns(2, gap="small")
                with ic1:
                    st.image(pair["orig_png"], caption=f"Citra Asli ({pair['filename']})", width="stretch")
                with ic2:
                    st.image(pair["overlay_png"], caption="Overlay Area Longsor", width="stretch")

st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# FITUR UTAMA SISTEM
# ==============================================================================
st.subheader("Fitur Utama Sistem")
f1, f2, f3, f4 = st.columns(4, gap="medium")
with f1:
    render_step_card(
        "Deteksi AI",
        "Segmentasi U-Net",
        "Menghasilkan mask biner, overlay transparan 45%, heatmap probabilitas, dan estimasi luas area terdampak.",
    )
with f2:
    render_step_card(
        "Spasial Otomatis",
        "Cek Georeferensi",
        "Membaca GeoTIFF, world file (.tfw/.prj), GCP/RPC, hingga EXIF GPS kamera secara otomatis tanpa menebak koordinat.",
    )
with f3:
    render_step_card(
        "Topografi DEM",
        "Analisis Terrain",
        "Menampilkan elevasi DEMNAS, hillshade, kemiringan lereng, kerawanan lereng indikatif, serta profil elevasi titik ke titik.",
    )
with f4:
    render_step_card(
        "Siap Dokumentasi",
        "Ekspor Multi-Format",
        "Unduh poligon deteksi ke GeoJSON, Shapefile ZIP, KML, CSV, paket PNG hasil, dan laporan ringkas PDF.",
    )

st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# CARA PENGGUNAAN 3 LANGKAH
# ==============================================================================
st.subheader("Cara Penggunaan")
s1, s2, s3 = st.columns(3, gap="medium")
with s1:
    render_step_card(
        "Langkah 1",
        "Unggah Citra RGB",
        "Pilih satu citra (JPG, PNG, atau TIF/TIFF hingga 20 MB) pada Deteksi Tunggal, "
        "atau unggah hingga 30 citra sekaligus pada halaman Batch Upload.",
    )
with s2:
    render_step_card(
        "Langkah 2",
        "Atur Threshold & Resolusi",
        "Sesuaikan ambang probabilitas (default 0.50), pilih wilayah referensi, dan isi "
        "resolusi piksel (meter/piksel) bila citra belum bergeoreferensi.",
    )
with s3:
    render_step_card(
        "Langkah 3",
        "Tinjau Peta & Ekspor Laporan",
        "Amati mask biner, overlay, serta heatmap; petakan citra bergeoreferensi di Peta Interaktif "
        "beserta layer DEMNAS lalu unduh laporan PDF atau vektor spasial.",
    )

st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# RINGKASAN METRIK EVALUASI MODEL
# ==============================================================================
st.subheader("Ringkasan Metrik Evaluasi Model (Data Test)")
metrics_df = load_eval_metrics(get_metrics_csv_path())
if metrics_df is None or metrics_df.empty:
    st.info("Data metrik belum tersedia.")
else:
    cols = st.columns(min(len(metrics_df), 3), gap="medium")
    for idx, row in metrics_df.iterrows():
        metric_name = str(row["Metrik"])
        metric_val = float(row["Nilai"])
        with cols[idx % len(cols)]:
            render_metric_card(
                label=metric_name,
                value=f"{metric_val:.4f}",
                subtitle=f"{metric_val * 100:.2f}%" if 0.0 <= metric_val <= 1.0 else None,
            )

st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
render_disclaimer(include_other_region_warning=False)
