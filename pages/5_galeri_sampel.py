"""Halaman 5: Galeri Sampel — eksplorasi sampel dataset/sample_data beserta Dice & IoU per sampel."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from core.config import (
    DATASET_REGIONS,
    DEFAULT_THRESHOLD,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    THRESHOLD_STEP,
    find_child_ci,
    get_active_data_root,
    get_region_dirs,
    get_test_split_path,
    is_image_file,
)
from core.inference import (
    compute_sample_metrics,
    create_error_map_image,
    create_mask_image,
    create_overlay_image,
    load_model_safe,
    predict_prob,
    resize_prob,
    to_mask,
)
from core.ui import render_metric_card, render_page_header


@st.cache_data(show_spinner=False)
def _load_test_split_lookup(csv_path_str: str | None) -> set[tuple[str, str]]:
    """Baca sample_data/test_split.csv menjadi himpunan (region_lower, filename_lower)."""
    if not csv_path_str:
        return set()
    p = Path(csv_path_str)
    if not p.is_file():
        return set()
    try:
        df = pd.read_csv(p)
        cols_lower = {c.strip().lower(): c for c in df.columns}
        if "region" not in cols_lower or "name" not in cols_lower:
            return set()
        r_col, n_col = cols_lower["region"], cols_lower["name"]
        pairs: set[tuple[str, str]] = set()
        for _, row in df.iterrows():
            reg = str(row[r_col]).strip().lower()
            nm = Path(str(row[n_col]).strip()).stem.lower()
            if reg and nm:
                pairs.add((reg, nm))
        return pairs
    except Exception:
        return set()


def _load_ground_truth_mask(mask_path: Path) -> np.ndarray:
    """Baca mask ground truth (mendukung 0/1 maupun 0/255 sesuai notebook)."""
    with Image.open(mask_path) as m_im:
        arr = np.asarray(m_im.convert("L"))
    thr_true = 127.5 if float(arr.max()) > 1.0 else 0.5
    return (arr > thr_true).astype(np.uint8)


render_page_header(
    "Galeri Sampel",
    "Bandingkan citra asli, ground truth, prediksi model U-Net, overlay, serta nilai Dice dan IoU per sampel.",
    badge="Eksplorasi Dataset CAS",
)

data_root, data_source_label = get_active_data_root()
if data_root is None:
    st.info(
        "Folder 'Dataset Longsor' maupun 'sample_data' belum tersedia atau belum berisi citra. "
        "Jalankan 'python scripts/make_sample_data.py' untuk menyiapkan subset sampel."
    )
    st.stop()

# Deteksi wilayah yang tersedia
available_regions: list[str] = []
region_files_map: dict[str, list[Path]] = {}
for reg in DATASET_REGIONS:
    dirs = get_region_dirs(data_root, reg)
    if dirs["img"] is not None:
        imgs = sorted(p for p in dirs["img"].iterdir() if is_image_file(p))
        if imgs:
            available_regions.append(reg)
            region_files_map[reg] = imgs

if not available_regions:
    st.info(f"Tidak ditemukan berkas citra pada sumber data '{data_source_label}'.")
    st.stop()

test_split_path = get_test_split_path()
test_split_pairs = _load_test_split_lookup(str(test_split_path) if test_split_path else None)
has_test_split = len(test_split_pairs) > 0

with st.container(border=True):
    region, sensitivity = st.columns(2, gap="medium")
    selected_region = region.selectbox("Wilayah Sampel", options=available_regions, index=0)
    threshold = sensitivity.slider(
        "Threshold Prediksi",
        min_value=MIN_THRESHOLD,
        max_value=MAX_THRESHOLD,
        value=float(st.session_state.get("gallery_threshold", DEFAULT_THRESHOLD)),
        step=THRESHOLD_STEP,
    )
    st.session_state["gallery_threshold"] = threshold

files_in_region = region_files_map[selected_region]
total_files = len(files_in_region)
idx_key = f"gallery_idx_{selected_region}"
if idx_key not in st.session_state or st.session_state[idx_key] >= total_files:
    st.session_state[idx_key] = 0

ctrl1, ctrl2 = st.columns([3, 1], gap="medium", vertical_alignment="center")
with ctrl2:
    if st.button("Acak Sampel", type="secondary", width="stretch", disabled=total_files == 1):
        choices = [i for i in range(total_files) if i != st.session_state[idx_key]]
        st.session_state[idx_key] = random.choice(choices)
        st.rerun()

if total_files == 1:
    sample_idx = 0
    ctrl1.caption(f"Satu sampel tersedia untuk {selected_region}.")
else:
    sample_idx = ctrl1.slider(
        f"Pilih Indeks Sampel ({selected_region} — total {total_files} citra)",
        min_value=0,
        max_value=total_files - 1,
        key=idx_key,
    )

img_path = files_in_region[sample_idx]
dirs = get_region_dirs(data_root, selected_region)
mask_path = find_child_ci(dirs["mask"], img_path.name) if dirs["mask"] else None

# Informasi sumber & status partisi test
is_verified_test = (selected_region.lower(), img_path.stem.lower()) in test_split_pairs
if has_test_split and is_verified_test:
    st.success(f"Sumber data: **{data_source_label}**  |  Berkas: **{img_path.name}**  |  Label: **Data Test**")
elif has_test_split:
    st.info(
        f"Sumber data: **{data_source_label}**  |  Berkas: **{img_path.name}**  |  "
        "Catatan: Sampel ini tidak tercantum di test_split.csv sehingga belum tentu murni data test."
    )
else:
    st.info(
        f"Sumber data: **{data_source_label}**  |  Berkas: **{img_path.name}**  |  "
        "Catatan: Berkas test_split.csv tidak tersedia sehingga sampel yang ditampilkan belum tentu murni data test."
    )

model, model_err = load_model_safe()
if model_err or model is None:
    st.error(model_err or "Model U-Net gagal dimuat.")
    st.stop()

with Image.open(img_path) as im_raw:
    orig_img = im_raw.convert("RGB")
orig_hw = (orig_img.height, orig_img.width)

# Cache probabilitas mentah di session_state agar perubahan threshold terasa instan
cache_key = f"{selected_region}::{img_path.name}"
if st.session_state.get("gallery_cached_key") != cache_key:
    with st.spinner("Menjalankan prediksi U-Net pada sampel..."):
        prob_256 = predict_prob(orig_img, model=model, resize_to_original=False)
        prob_orig = resize_prob(prob_256, orig_hw)
    st.session_state["gallery_cached_key"] = cache_key
    st.session_state["gallery_prob_256"] = prob_256
    st.session_state["gallery_prob_orig"] = prob_orig

prob_256 = st.session_state["gallery_prob_256"]
pred_mask = to_mask(prob_256, thr=threshold, output_shape=orig_hw)
pred_img = create_mask_image(pred_mask)
overlay_img = create_overlay_image(orig_img, pred_mask)

gt_mask = _load_ground_truth_mask(mask_path) if mask_path is not None else None
gt_img = create_mask_image(gt_mask) if gt_mask is not None else None

# Tampilkan 4 panel utama
with st.container(key="gallery"):
    p1, p2, p3, p4 = st.columns(4, gap="medium")
with p1:
    st.markdown("**Citra Asli**")
    st.image(orig_img, width="stretch")
with p2:
    st.markdown("**Ground Truth**")
    if gt_img is not None:
        st.image(gt_img, width="stretch")
    else:
        st.warning("Mask ground truth tidak ditemukan.")
with p3:
    st.markdown(f"**Prediksi (thr {threshold:.2f})**")
    st.image(pred_img, width="stretch")
with p4:
    st.markdown("**Overlay Merah (45%)**")
    st.image(overlay_img, width="stretch")

# Metrik per sampel (Dice, IoU, dll.)
if gt_mask is not None:
    if gt_mask.shape != pred_mask.shape:
        pred_eval = to_mask(prob_256, thr=threshold, output_shape=gt_mask.shape)
    else:
        pred_eval = pred_mask

    sample_metrics = compute_sample_metrics(gt_mask, pred_eval)
    st.subheader("Evaluasi Sampel Ini")
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_metric_card("Dice Score", f"{sample_metrics['dice']:.4f}")
    with m2:
        render_metric_card("IoU (Jaccard)", f"{sample_metrics['iou']:.4f}")
    with m3:
        render_metric_card("Precision", f"{sample_metrics['precision']:.4f}")
    with m4:
        render_metric_card("Recall", f"{sample_metrics['recall']:.4f}")

    # Peta kesalahan TP / FP / FN / TN (selaras dengan CELL 20-22 notebook)
    with st.expander("Peta Kesalahan Prediksi (TP / FP / FN / TN)", expanded=False):
        err_img, counts = create_error_map_image(gt_mask, pred_eval)
        ec1, ec2 = st.columns([1.1, 1.4], gap="large")
        with ec1:
            st.image(err_img, caption="Hijau: TP | Merah: FP | Biru: FN | Hitam: TN", width="stretch")
        with ec2:
            st.markdown(
                f"""
                - **True Positive (TP — longsor terdeteksi benar):** {counts['TP']:,} piksel
                - **False Positive (FP — prediksi keliru):** {counts['FP']:,} piksel
                - **False Negative (FN — longsor terlewat):** {counts['FN']:,} piksel
                - **True Negative (TN — non-longsor benar):** {counts['TN']:,} piksel
                - **Pixel Accuracy:** {sample_metrics['pixel_accuracy']:.4f}
                """
            )
