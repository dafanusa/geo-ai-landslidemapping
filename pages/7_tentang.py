"""Halaman 7: Tentang — arsitektur U-Net, fungsi loss, dataset CAS, augmentasi, dan keterbatasan."""

from __future__ import annotations

from html import escape

import streamlit as st

from core.config import DEVELOPERS, IMG_SIZE, MODEL_FILENAME, TRAINING_DATASET_INFO
from core.ui import render_disclaimer, render_metric_card, render_page_header

render_page_header(
    "Tentang Geo-AI Landslide Mapping",
    "Penelitian ini menguji kemampuan U-Net dalam mengenali dan memetakan area longsor pada citra Lombok dan Palu.",
    badge="Model dan dataset",
)

# Ringkasan singkat parameter faktual
m1, m2, m3, m4 = st.columns(4, gap="medium")
with m1:
    render_metric_card("Ukuran Input", f"{IMG_SIZE} x {IMG_SIZE} px", subtitle="RGB 3 kanal")
with m2:
    render_metric_card("Total Parameter", "7.771.873", subtitle="UNet_Landslide (.keras)")
with m3:
    render_metric_card("Dataset CAS", "1.253 pasang", subtitle="Lombok 436 + Palu 817")
with m4:
    render_metric_card("Pembagian Data", "70 / 15 / 15", subtitle="Train / Val / Test")

st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

c_left, c_right = st.columns(2, gap="large")

with c_left:
    st.subheader("Arsitektur U-Net")
    st.markdown(
        f"""
        Model menggunakan arsitektur **UNet_Landslide** (`{MODEL_FILENAME}`) berbasis TensorFlow/Keras 3
        yang memetakan citra RGB berukuran `{IMG_SIZE} x {IMG_SIZE} x 3` ke peta probabilitas sigmoid
        berukuran `{IMG_SIZE} x {IMG_SIZE} x 1`:

        1. **Encoder (Contracting Path):** 4 blok konvolusi dengan jumlah filter bertingkat
           `32 → 64 → 128 → 256`. Setiap blok terdiri atas dua lapisan `Conv2D (3x3, ReLU, padding="same")`
           yang diikuti `BatchNormalization`, lalu diturunkan resolusinya dengan `MaxPooling2D (2x2)`.
        2. **Bottleneck (Bridge):** Blok konvolusi `512` filter untuk menangkap konteks spasial beresolusi rendah.
        3. **Decoder (Expansive Path):** 4 tahap upsampling menggunakan `Conv2DTranspose (2x2, stride 2)`
           dengan *skip connection* (`Concatenate`) dari encoder yang bersesuaian (`256 → 128 → 64 → 32`).
        4. **Lapisan Output:** `Conv2D (1x1, aktivasi sigmoid)` menghasilkan probabilitas kelas longsor di rentang `[0, 1]`.
        """
    )

    st.subheader("Fungsi Loss & Pelatihan")
    st.markdown(
        """
        - **Fungsi Loss:** Kombinasi **BCE + Dice** (*Binary Cross-Entropy* + *Dice Loss*) untuk menyeimbangkan
          klasifikasi piksel dan tumpang-tindih bentuk area longsor pada data dengan kelas tidak seimbang.
        - **Optimizer:** Adam (`learning_rate = 1e-3`).
        - **Augmentasi Data:** Model dilatih dengan augmentasi data.
        - **Inferensi & Pascaproses:** Citra input diubah ukurannya ke `256 x 256` (`BILINEAR`) dan dinormalisasi
          `/ 255.0`; setelah prediksi, mask biner (`NEAREST`) dan peta probabilitas (`BILINEAR`) dikembalikan
          ke ukuran citra asli.
        """
    )

with c_right:
    st.subheader("Dataset CAS & Pembagian Data")
    st.markdown(
        f"""
        Model dilatih menggunakan citra satelit/udara RGB dari dataset **CAS (Chinese Academy of Sciences)**
        untuk dua wilayah di Indonesia:

        - **Lombok:** {TRAINING_DATASET_INFO['lombok_pairs']} pasang citra dan mask (`512 x 512` piksel RGB).
        - **Palu:** {TRAINING_DATASET_INFO['palu_pairs']} pasang citra dan mask (`512 x 512` piksel RGB).
        - **Total Pasangan:** {TRAINING_DATASET_INFO['lombok_pairs'] + TRAINING_DATASET_INFO['palu_pairs']} pasang.
        - **Rasio Split Data:** {TRAINING_DATASET_INFO['split_ratio']} (`877` data latih, `188` validasi, dan `188` data uji).
        """
    )

    st.subheader("Keterbatasan Sistem")
    st.markdown(
        """
        - **Generalisasi Wilayah:** Model hanya dilatih pada citra CAS Lombok dan Palu sehingga dapat mengalami
          penurunan akurasi pada jenis tutupan lahan, sensor, atau resolusi spasial yang berbeda.
        - **Sensitivitas Visual:** Tutupan awan, bayangan awan, tanah terbuka non-longsor, atau area kering dapat
          memicu positif palsu pada peta probabilitas.
        - **Georeferensi:** Tile citra CAS standar tidak menyimpan metadata koordinat geografis (CRS/transform),
          sehingga penempatan manual di Peta Interaktif hanya bersifat perkiraan.
        - **Bukan Alat Keputusan Tunggal:** Seluruh keluaran sistem bersifat indikatif dan wajib diverifikasi di lapangan.
        """
    )

render_disclaimer(include_other_region_warning=False)

st.html(f"""
    <section class="research-team" aria-labelledby="team-title">
        <h2 id="team-title">Tim penelitian</h2>
        <div class="team-members">
            <div>
                <span>Peneliti</span>
                <strong>{escape(DEVELOPERS[0])}</strong>
                <small>NIM 202310370311119</small>
            </div>
            <div>
                <span>Peneliti</span>
                <strong>{escape(DEVELOPERS[1])}</strong>
                <small>NIM 202310370311277</small>
            </div>
            <div>
                <span>Dosen pengampu</span>
                <strong>Dr. Ir. Agus Eko Minarno</strong>
                <small>S.Kom., M.Kom., IPM.</small>
            </div>
        </div>
    </section>
""")
