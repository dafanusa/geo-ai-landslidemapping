"""Halaman 1: Beranda — landing page bergaya GeoAI modern dengan visual longsor, fitur utama, metrik, dan disclaimer."""

from __future__ import annotations

import io
from base64 import b64encode

import numpy as np
from PIL import Image
import streamlit as st

from core.config import (
    BASE_DIR,
    MAX_BATCH_FILES,
    MAX_SINGLE_UPLOAD_MB,
    get_active_data_root,
    get_metrics_csv_path,
    get_region_dirs,
)
from core.inference import create_overlay_image
from core.metrics import load_eval_metrics
from core.ui import render_disclaimer, render_section_heading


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


# Garis ikon memakai koordinat 24 × 24 agar tetap tajam di semua ukuran.
ICONS = {
    "deteksi": "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M2 12h20M8 9l2-2 2 2m-4 6h8",
    "batch": "m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
    "peta": "M2 5l7-3 6 3 7-3v17l-7 3-6-3-7 3zM9 2v17M15 5v17",
    "galeri": "M3 3h18v18H3zM3 17l5-5 3 3 5-6 5 6M10 8a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
    "evaluasi": "M3 3v18h18M8 16v-5m5 5V5m5 11V8",
    "tentang": "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M11 11h1v6m-1 0h2M12 7v.5",
    "upload": "M12 16V3m-6 6 6-6 6 6M3 15v6h18v-6",
    "target": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0M12 1v4m0 14v4M1 12h4m14 0h4",
    "check": "M21 12a9 9 0 1 1-9-9 9 9 0 0 1 4 1M8 11l4 4 10-11",
    "overlap": "M15 9a6 6 0 1 1-12 0 6 6 0 0 1 12 0M21 15a6 6 0 1 1-12 0 6 6 0 0 1 12 0",
}


def icon(name: str) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#B18722" '
        'stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'<path d="{ICONS[name]}"/></svg>'
    )
    data = b64encode(svg.encode()).decode()
    return f'<img class="line-icon" src="data:image/svg+xml;base64,{data}" alt="">'


pages = st.session_state["_pages"]
with st.container(key="hero"):
    intro, visual = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with intro:
        st.html("""
            <div class="hero-copy">
                <div class="eyebrow">Artificial Intelligence &amp; Geospatial</div>
                <h1>Deteksi Tanah Longsor Berbasis <em>Kecerdasan Buatan</em></h1>
                <p>Identifikasi dan petakan area longsor pada citra satelit atau udara
                dengan teknologi deep learning berbasis U-Net.</p>
            </div>
        """)
        with st.container(horizontal=True, key="hero-actions"):
            st.page_link(pages["deteksi"], label="Mulai Deteksi", icon=":material/image_search:")
            st.page_link(pages["peta"], label="Jelajahi Peta", icon=":material/map:")
    with visual:
        hero_path = BASE_DIR / "assets" / "hero_longsor.jpg"
        if hero_path.is_file():
            with st.container(key="hero-image", gap=None):
                st.image(str(hero_path), width="stretch")
                st.html('<div class="figure-label">Ilustrasi area longsor dan kontur lereng</div>')

metrics = load_eval_metrics(get_metrics_csv_path())
if metrics is not None and not metrics.empty:
    values = dict(zip(metrics["Metrik"], metrics["Nilai"]))
    highlights = [
        ("Pixel Accuracy", "Akurasi Piksel", "target"),
        ("Precision", "Precision", "check"),
        ("Recall", "Recall", "evaluasi"),
        ("IoU", "IoU", "overlap"),
    ]
    stats = "".join(
        f'<div class="stat">{icon(symbol)}<div><strong>{values[name]:.2%}</strong>'
        f'<span>{label}</span></div></div>'
        for name, label, symbol in highlights if name in values
    )
    if stats:
        st.html(f'<section class="stats" aria-label="Evaluasi model pada data uji">{stats}</section>')

render_section_heading(
    "Eksplorasi", "Fitur Utama",
    "Mulai dari satu citra, bandingkan sampel, atau telusuri hasil deteksi pada peta.",
)
features = [
    ("deteksi", "Deteksi", f"Unggah satu citra untuk melihat detail atau hingga {MAX_BATCH_FILES} citra untuk membandingkan hasilnya."),
    ("peta", "Peta Interaktif", "Lihat lokasi deteksi, garis kontur, dan kemiringan lereng pada peta."),
    ("galeri", "Galeri Sampel", "Bandingkan prediksi U-Net dengan anotasi acuan dari Lombok dan Palu."),
    ("evaluasi", "Evaluasi Model", "Pelajari metrik data uji dan grafik pelatihan untuk menilai performa model."),
    ("tentang", "Tentang Sistem", "Kenali arsitektur U-Net, sumber data penelitian, dan batasan penggunaan."),
]
with st.container(key="features"):
    for key, title, description in features:
        with st.container(key=f"feature-{key}", border=True):
            st.html(f'{icon(key)}<h3>{title}</h3><p>{description}</p>')
            st.page_link(pages[key], label=f"Buka {title}", icon=":material/arrow_forward:", icon_position="right")

steps = [
    ("upload", "Unggah Citra", f"Pilih satu atau beberapa berkas JPG, PNG, atau TIFF hingga {MAX_SINGLE_UPLOAD_MB} MB per citra."),
    ("galeri", "Pemrosesan Citra", "Sistem memeriksa koordinat dan menyiapkan citra RGB untuk model."),
    ("batch", "Segmentasi U-Net", "Model menghitung probabilitas longsor pada setiap piksel."),
    ("peta", "Visualisasi Hasil", "Tinjau mask dan overlay, lalu petakan hasil yang memiliki koordinat."),
]
with st.container(key="workflow"):
    render_section_heading("Alur kerja", "Bagaimana Sistem Bekerja?")
    cards = "".join(
        f'<div><div class="step-number">{icon(symbol)}{index:02}</div><h3>{title}</h3><p>{body}</p></div>'
        for index, (symbol, title, body) in enumerate(steps, start=1)
    )
    st.html(f'<div class="steps">{cards}</div>')

pairs = _load_showcase_pairs()
if pairs:
    render_section_heading(
        "Dataset CAS", "Contoh Hasil Anotasi",
        "Warna merah menunjukkan area longsor pada anotasi acuan (ground truth). "
        "Untuk membandingkannya dengan prediksi U-Net, buka Galeri Sampel.",
    )
    for col, pair in zip(st.columns(len(pairs), gap="medium"), pairs):
        with col, st.container(border=True):
            st.markdown(f"**{pair['title']}** · {pair['pct']:.2f}% area longsor")
            with st.container(key=f"pair-{pair['region']}", horizontal=True):
                st.image(pair["orig_png"], caption=f"Citra asli · {pair['filename']}", width="stretch")
                st.image(pair["overlay_png"], caption="Overlay ground truth", width="stretch")

with st.container(key="start-analysis", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.html("<h2>Mulai Analisis Citra Anda</h2>")
    st.page_link(pages["deteksi"], label="Mulai Deteksi Sekarang", icon=":material/arrow_forward:", icon_position="right")
render_disclaimer()
