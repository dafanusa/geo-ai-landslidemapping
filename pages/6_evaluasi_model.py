"""Halaman 6: Evaluasi Model — metrik uji, grafik riwayat training, dan penjelasan tiap metrik."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.config import (
    PALETTE,
    get_history_csv_path,
    get_metrics_csv_path,
)
from core.metrics import (
    get_metric_pairs,
    load_eval_metrics,
    load_training_history,
)
from core.ui import (
    apply_minimal_plotly_layout,
    render_metric_card,
    render_page_header,
)

render_page_header(
    "Evaluasi Model",
    "Ringkasan metrik evaluasi pada data uji dan riwayat proses pelatihan yang dibaca langsung dari berkas CSV.",
    badge="Performa & Pelatihan",
)

# 1. Metrik evaluasi test (models/unet_aug_metrics.csv)
st.subheader("Metrik Evaluasi Data Test")
metrics_df = load_eval_metrics(get_metrics_csv_path())

if metrics_df is None or metrics_df.empty:
    st.info("Data metrik belum tersedia.")
else:
    cols = st.columns(min(len(metrics_df), 3), gap="medium")
    for idx, row in metrics_df.iterrows():
        with cols[idx % len(cols)]:
            val = float(row["Nilai"])
            render_metric_card(
                label=str(row["Metrik"]),
                value=f"{val:.4f}",
                subtitle=f"{val * 100:.2f}%" if 0.0 <= val <= 1.0 else None,
            )

    display_df = metrics_df.copy()
    display_df["Nilai"] = display_df["Nilai"].map(lambda v: round(float(v), 6))
    st.dataframe(display_df, width="stretch", hide_index=True)

st.markdown("<hr/>", unsafe_allow_html=True)

# 2. Riwayat pelatihan (models/training_history_aug.csv)
st.subheader("Grafik Riwayat Pelatihan (Training vs Validation)")
history_df = load_training_history(get_history_csv_path())

if history_df is None or history_df.empty:
    st.info("Data metrik belum tersedia.")
else:
    pairs = get_metric_pairs(history_df)
    if not pairs:
        st.info("Data metrik belum tersedia.")
    else:
        for train_col, val_col, title_label in pairs:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=history_df["epoch"],
                    y=history_df[train_col],
                    mode="lines+markers",
                    name=f"Training ({train_col})",
                    line=dict(color=str(PALETTE["chart_gray"]), width=2),
                    marker=dict(size=5),
                )
            )
            if val_col is not None:
                fig.add_trace(
                    go.Scatter(
                        x=history_df["epoch"],
                        y=history_df[val_col],
                        mode="lines+markers",
                        name=f"Validation ({val_col})",
                        line=dict(color=str(PALETTE["accent"]), width=2.4),
                        marker=dict(size=5),
                    )
                )

            apply_minimal_plotly_layout(
                fig,
                title=f"{title_label} per Epoch",
                xaxis_title="Epoch",
                yaxis_title=title_label,
            )
            fig.update_layout(height=360)
            st.plotly_chart(fig, width="stretch")

        with st.expander("Lihat Tabel Riwayat Pelatihan", expanded=False):
            st.dataframe(history_df, width="stretch", hide_index=True)

st.markdown("<hr/>", unsafe_allow_html=True)

# 3. Penjelasan arti tiap metrik segmentasi
st.subheader("Penjelasan Metrik Evaluasi")
metric_explanations = [
    (
        "Precision",
        "Proporsi piksel yang diprediksi sebagai longsor dan memang benar merupakan longsor (TP / (TP + FP)). "
        "Nilai tinggi menandakan positif palsu rendah.",
    ),
    (
        "Recall",
        "Proporsi piksel longsor aktual yang berhasil ditemukan oleh model (TP / (TP + FN)). "
        "Nilai tinggi berarti lebih sedikit area longsor yang terlewat.",
    ),
    (
        "F1-score",
        "Rata-rata harmonik antara Precision dan Recall (2 x Precision x Recall / (Precision + Recall)). "
        "Menyeimbangkan ketepatan prediksi dan cakupan deteksi.",
    ),
    (
        "IoU (Intersection over Union)",
        "Rasio irisan terhadap gabungan area prediksi dan ground truth (TP / (TP + FP + FN)). "
        "Metrik standar untuk mengukur ketepatan tumpang-tindih spasial pada segmentasi citra.",
    ),
    (
        "Dice",
        "Mengukur kesamaan himpunan antara mask prediksi dan ground truth (2 x TP / (2 x TP + FP + FN)). "
        "Untuk segmentasi biner, nilainya ekuivalen secara matematis dengan F1-score pada tingkat piksel.",
    ),
    (
        "Pixel Accuracy",
        "Persentase seluruh piksel (baik longsor maupun non-longsor) yang terklasifikasi benar ((TP + TN) / Total Piksel). "
        "Perlu dibaca bersama IoU/Dice/F1 karena latar belakang non-longsor biasanya sangat dominan.",
    ),
]

c1, c2 = st.columns(2, gap="medium")
for idx, (m_title, m_desc) in enumerate(metric_explanations):
    target_col = c1 if idx % 2 == 0 else c2
    with target_col:
        st.markdown(
            f"""
            <div class="minimal-card" style="margin-bottom:0.75rem;">
                <div class="minimal-card-title">{m_title}</div>
                <div class="minimal-card-body">{m_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
