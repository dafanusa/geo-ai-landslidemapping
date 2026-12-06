"""Halaman 3: Batch Upload — deteksi georeferensi otomatis, ringkasan status, progress bar, ekspor CSV/ZIP/PDF."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DEFAULT_THRESHOLD,
    MAX_BATCH_FILES,
    MAX_SINGLE_UPLOAD_MB,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    PALETTE,
    REGION_OPTIONS,
    THRESHOLD_STEP,
)
from core.geo_check import GEOREF_STATUS_LABELS, inspect_georef
from core.geo_utils import load_study_areas_gdf
from core.inference import (
    compute_stats,
    create_heatmap_bytes,
    create_mask_image,
    create_overlay_image,
    image_to_png_bytes,
    load_model_safe,
    predict_prob,
    resize_prob,
    to_mask,
    validate_and_load_image,
)
from core.report import generate_batch_report_pdf
from core.ui import (
    apply_minimal_plotly_layout,
    render_disclaimer,
    render_georef_panel,
    render_input_guidance,
    render_metric_card,
    render_page_header,
)

_COMPANION_EXTS = {".tfw", ".tifw", ".wld", ".jgw", ".pgw", ".prj"}

render_page_header(
    "Batch Upload",
    f"Analisis sekaligus hingga {MAX_BATCH_FILES} citra (maks. {MAX_SINGLE_UPLOAD_MB} MB per berkas) beserta deteksi georeferensi otomatis.",
    badge="Pemrosesan Kolektif",
)

with st.sidebar:
    st.subheader("Parameter Batch")
    threshold = st.slider(
        "Threshold Probabilitas",
        min_value=MIN_THRESHOLD,
        max_value=MAX_THRESHOLD,
        value=float(st.session_state.get("batch_threshold", DEFAULT_THRESHOLD)),
        step=THRESHOLD_STEP,
        help="Diterapkan seragam ke seluruh citra dalam batch.",
    )
    st.session_state["batch_threshold"] = threshold

    px_size_input = st.number_input(
        "Resolusi Piksel (meter/piksel)",
        min_value=0.0,
        max_value=1000.0,
        value=float(st.session_state.get("batch_px_size", 0.0)),
        step=0.5,
        format="%.2f",
        help="Opsional. Jika 0.00, resolusi asli GeoTIFF akan dipakai otomatis bila tersedia.",
    )
    st.session_state["batch_px_size"] = px_size_input

    region = st.selectbox(
        "Wilayah Citra",
        options=REGION_OPTIONS,
        index=REGION_OPTIONS.index(st.session_state.get("batch_region", REGION_OPTIONS[0])),
    )
    st.session_state["batch_region"] = region

with st.expander("Panduan Input Citra", expanded=False):
    render_input_guidance()

model, model_err = load_model_safe()
if model_err:
    st.error(model_err)

uploaded_files = st.file_uploader(
    f"Unggah beberapa citra (maks. {MAX_BATCH_FILES} citra; dapat menyertakan .tfw/.tifw/.wld/.prj pendamping)",
    type=["jpg", "jpeg", "png", "tif", "tiff", "tfw", "tifw", "wld", "prj"],
    accept_multiple_files=True,
)

if uploaded_files:
    companion_map = {
        uf.name: uf.getvalue()
        for uf in uploaded_files
        if Path(uf.name).suffix.lower() in _COMPANION_EXTS
    }
    image_uploads = [
        uf for uf in uploaded_files if Path(uf.name).suffix.lower() not in _COMPANION_EXTS
    ]

    if not image_uploads:
        st.info("Unggah minimal satu berkas citra (JPG/PNG/TIF/TIFF) selain file pendamping.")
    elif len(image_uploads) > MAX_BATCH_FILES:
        st.error(
            f"Jumlah citra diunggah ({len(image_uploads)}) melebihi batas maksimal "
            f"{MAX_BATCH_FILES} berkas per batch. Kurangi jumlah berkas terlebih dahulu."
        )
    else:
        run_btn = st.button(
            f"Proses {len(image_uploads)} Citra",
            type="primary",
            disabled=(model is None),
        )
        if run_btn:
            if model is None:
                st.error("Model U-Net belum tersedia.")
            else:
                study_gdf, _ = load_study_areas_gdf()
                batch_items: list[dict[str, Any]] = []
                progress_bar = st.progress(0, text="Memulai pemrosesan batch...")

                with st.spinner("Memeriksa georeferensi dan menganalisis seluruh citra dalam batch..."):
                    total_n = len(image_uploads)
                    for idx, uf in enumerate(image_uploads, start=1):
                        progress_bar.progress(
                            (idx - 1) / total_n,
                            text=f"Memproses ({idx}/{total_n}): {uf.name}",
                        )
                        try:
                            file_bytes = uf.getvalue()
                            # 1. Periksa georeferensi ringan sekali per file
                            georef = inspect_georef(
                                file_bytes,
                                uf.name,
                                companion_files=companion_map or None,
                                study_gdf=study_gdf,
                            )
                            if georef["status"] == "invalid":
                                raise ValueError(georef.get("keterangan") or "Berkas tidak valid.")

                            # 2. Validasi dan muat citra RGB
                            orig_img, geo_meta = validate_and_load_image(
                                file_bytes=file_bytes,
                                filename=uf.name,
                                max_mb=MAX_SINGLE_UPLOAD_MB,
                            )

                            eff_px = (
                                px_size_input
                                if px_size_input > 0
                                else (georef.get("pixel_size_m") if georef["status"] == "georeferenced" else None)
                            )

                            prob_256 = predict_prob(orig_img, model=model, resize_to_original=False)
                            orig_hw = (orig_img.height, orig_img.width)
                            prob_orig = resize_prob(prob_256, orig_hw)
                            mask_orig = to_mask(prob_256, thr=threshold, output_shape=orig_hw)
                            stats = compute_stats(mask_orig, px_size=eff_px)

                            # Bangun marker hanya untuk georeferenced atau exif_gps (tanpa menebak!)
                            marker = None
                            bounds_folium = None
                            if georef["status"] == "georeferenced" and georef.get("bounds_wgs84"):
                                bw = georef["bounds_wgs84"]
                                bounds_folium = ((bw[1], bw[0]), (bw[3], bw[2]))
                                marker = {
                                    "filename": uf.name,
                                    "lat": float(georef["center_lat"]),
                                    "lon": float(georef["center_lon"]),
                                    "size_str": f"{orig_img.width}x{orig_img.height}",
                                    "landslide_pct": stats["landslide_pct"],
                                    "blob_count": stats["blob_count"],
                                    "area_ha": stats["area_ha"],
                                    "georef_status": "Bergeoreferensi",
                                    "crs": georef["crs"],
                                    "simulasi": georef["simulasi"],
                                }
                            elif georef["status"] == "exif_gps" and georef.get("center_lat") is not None:
                                marker = {
                                    "filename": uf.name,
                                    "lat": float(georef["center_lat"]),
                                    "lon": float(georef["center_lon"]),
                                    "size_str": f"{orig_img.width}x{orig_img.height}",
                                    "landslide_pct": stats["landslide_pct"],
                                    "blob_count": stats["blob_count"],
                                    "area_ha": stats["area_ha"],
                                    "georef_status": "titik kamera (EXIF)",
                                    "crs": georef["crs"],
                                    "simulasi": georef["simulasi"],
                                }

                            batch_items.append(
                                {
                                    "filename": uf.name,
                                    "status": "Berhasil",
                                    "error": "",
                                    "orig_img": orig_img,
                                    "prob_256": prob_256,
                                    "prob": prob_orig,
                                    "mask": mask_orig,
                                    "orig_hw": orig_hw,
                                    "size_str": f"{orig_img.width}x{orig_img.height}",
                                    "geo_meta": geo_meta,
                                    "georef": georef,
                                    "bounds_folium": bounds_folium,
                                    "stats": stats,
                                    "marker": marker,
                                }
                            )
                        except Exception as exc:
                            fail_georef = inspect_georef(
                                uf.getvalue(), uf.name, companion_files=companion_map or None
                            )
                            batch_items.append(
                                {
                                    "filename": uf.name,
                                    "status": "Gagal",
                                    "error": str(exc),
                                    "orig_img": None,
                                    "prob_256": None,
                                    "prob": None,
                                    "mask": None,
                                    "orig_hw": None,
                                    "size_str": "-",
                                    "geo_meta": {},
                                    "georef": fail_georef,
                                    "bounds_folium": None,
                                    "stats": None,
                                    "marker": None,
                                }
                            )

                    progress_bar.progress(1.0, text=f"Selesai memproses {total_n} berkas.")

                st.session_state["batch_results"] = {
                    "items": batch_items,
                    "region": region,
                }

batch_state = st.session_state.get("batch_results")
if batch_state is not None and batch_state.get("items"):
    items: list[dict[str, Any]] = batch_state["items"]

    # Hitung ulang mask, statistik, dan marker secara real-time saat threshold/px_size berubah
    for item in items:
        if item["status"] == "Berhasil" and item["prob_256"] is not None:
            g_info = item.get("georef") or {}
            eff_px = (
                px_size_input
                if px_size_input > 0
                else (g_info.get("pixel_size_m") if g_info.get("status") == "georeferenced" else None)
            )
            mask_orig = to_mask(item["prob_256"], thr=threshold, output_shape=item["orig_hw"])
            stats = compute_stats(mask_orig, px_size=eff_px)
            item["mask"] = mask_orig
            item["stats"] = stats
            if item.get("marker") is not None:
                item["marker"]["landslide_pct"] = stats["landslide_pct"]
                item["marker"]["blob_count"] = stats["blob_count"]
                item["marker"]["area_ha"] = stats["area_ha"]
            item["overlay_img"] = create_overlay_image(item["orig_img"], mask_orig)
            item["mask_img"] = create_mask_image(mask_orig)

    ok_items = [it for it in items if it["status"] == "Berhasil"]
    fail_items = [it for it in items if it["status"] != "Berhasil"]

    # Ringkasan KPI Batch
    avg_pct = float(np.mean([it["stats"]["landslide_pct"] for it in ok_items])) if ok_items else 0.0
    avg_blob = float(np.mean([it["stats"]["blob_count"] for it in ok_items])) if ok_items else 0.0
    total_ha_vals = [it["stats"]["area_ha"] for it in ok_items if it["stats"].get("area_ha") is not None]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_metric_card("Total Berkas", str(len(items)), subtitle=f"{len(ok_items)} berhasil, {len(fail_items)} gagal")
    with k2:
        render_metric_card("Rata-rata % Longsor", f"{avg_pct:.2f}%", subtitle=f"Threshold {threshold:.2f}")
    with k3:
        render_metric_card("Rata-rata Blob", f"{avg_blob:.1f}", subtitle="Per citra berhasil")
    with k4:
        ha_txt = f"{sum(total_ha_vals):.2f} ha" if total_ha_vals else "-"
        render_metric_card("Total Estimasi Luas", ha_txt, subtitle="Otomatis dari GeoTIFF / input")

    # Ringkasan Status Georeferensi Batch (jumlah per status + tabel)
    st.subheader("Ringkasan & Tabel Status Georeferensi")
    status_counts: dict[str, int] = {}
    georef_rows = []
    for it in items:
        g = it.get("georef") or {}
        st_code = str(g.get("status", "none"))
        status_counts[st_code] = status_counts.get(st_code, 0) + 1
        in_sa = g.get("dalam_study_area")
        sa_str = "Ya" if in_sa is True else ("Luar wilayah" if in_sa is False else "-")
        georef_rows.append(
            {
                "nama_file": it["filename"],
                "status": f"{st_code} ({GEOREF_STATUS_LABELS.get(st_code, (st_code,))[0]})",
                "CRS": g.get("crs") or "-",
                "lat": round(float(g["center_lat"]), 6) if g.get("center_lat") is not None else None,
                "lon": round(float(g["center_lon"]), 6) if g.get("center_lon") is not None else None,
                "dalam_study_area": sa_str,
            }
        )

    sc_cols = st.columns(6, gap="small")
    for idx_s, (code, label) in enumerate(
        [
            ("georeferenced", "Bergeoreferensi"),
            ("gcps", "GCP"),
            ("rpc", "RPC"),
            ("exif_gps", "EXIF GPS"),
            ("none", "Tanpa Lokasi"),
            ("invalid", "Tidak Valid"),
        ]
    ):
        with sc_cols[idx_s]:
            render_metric_card(label, str(status_counts.get(code, 0)))

    st.dataframe(pd.DataFrame(georef_rows), width="stretch", hide_index=True)

    # Tabel hasil deteksi
    st.subheader("Tabel Ringkasan Hasil Deteksi")
    table_rows = []
    for it in items:
        g = it.get("georef") or {}
        if it["status"] == "Berhasil":
            st_d = it["stats"]
            table_rows.append(
                {
                    "Nama File": it["filename"],
                    "Ukuran (px)": it["size_str"],
                    "% Area Longsor": round(st_d["landslide_pct"], 2),
                    "Jumlah Blob": st_d["blob_count"],
                    "Estimasi Luas (ha)": round(st_d["area_ha"], 3) if st_d.get("area_ha") is not None else None,
                    "Status Georef": g.get("status", "none"),
                    "Status": it["status"],
                    "Keterangan": "OK",
                }
            )
        else:
            table_rows.append(
                {
                    "Nama File": it["filename"],
                    "Ukuran (px)": "-",
                    "% Area Longsor": None,
                    "Jumlah Blob": None,
                    "Estimasi Luas (ha)": None,
                    "Status Georef": g.get("status", "invalid"),
                    "Status": "Gagal",
                    "Keterangan": it["error"],
                }
            )

    summary_df = pd.DataFrame(table_rows)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    # Grafik batang % area longsor per file
    if ok_items:
        st.subheader("Grafik Persentase Area Longsor per Berkas")
        bar_df = summary_df[summary_df["Status"] == "Berhasil"].sort_values(
            by="% Area Longsor", ascending=False
        )
        bar_colors = [
            str(PALETTE["landslide"]) if val >= 15.0 else str(PALETTE["accent"])
            for val in bar_df["% Area Longsor"]
        ]
        fig = go.Figure(
            data=[
                go.Bar(
                    x=bar_df["Nama File"],
                    y=bar_df["% Area Longsor"],
                    marker_color=bar_colors,
                    text=[f"{v:.2f}%" for v in bar_df["% Area Longsor"]],
                    textposition="outside",
                )
            ]
        )
        apply_minimal_plotly_layout(
            fig,
            title="Persentase Area Longsor Terdeteksi",
            xaxis_title="Berkas Citra",
            yaxis_title="Area Longsor (%)",
        )
        fig.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig, width="stretch")

        # Galeri thumbnail overlay + Info Georeferensi di dalam expander detail
        st.subheader("Galeri Overlay & Info Georeferensi Per Berkas")
        cols_per_row = 3
        for start_i in range(0, len(ok_items), cols_per_row):
            row_items = ok_items[start_i : start_i + cols_per_row]
            cols = st.columns(cols_per_row, gap="medium")
            for col_idx, it in enumerate(row_items):
                with cols[col_idx]:
                    st.image(
                        it["overlay_img"],
                        caption=f"{it['filename']} — {it['stats']['landslide_pct']:.2f}% ({it['stats']['blob_count']} blob)",
                        width="stretch",
                    )
                    with st.expander(f"Detail: {it['filename']}", expanded=False):
                        render_georef_panel(it["georef"])
                        d1, d2 = st.columns(2)
                        with d1:
                            st.image(it["orig_img"], caption="Citra Asli", width="stretch")
                            st.image(it["mask_img"], caption="Mask Prediksi", width="stretch")
                        with d2:
                            st.image(it["overlay_img"], caption="Overlay 45%", width="stretch")
                            st.image(create_heatmap_bytes(it["prob"], dpi=110), caption="Heatmap", width="stretch")
                        st_d = it["stats"]
                        luas_msg = f" | Luas: {st_d['area_ha']:.2f} ha" if st_d.get("area_ha") is not None else ""
                        st.caption(
                            f"Piksel longsor: {st_d['landslide_pixels']:,}/{st_d['total_pixels']:,} | "
                            f"Blob: {st_d['blob_count']}{luas_msg}"
                        )

    # Unduhan: CSV, ZIP (mask + overlay), dan PDF gabungan
    st.subheader("Unduh Hasil Batch")
    csv_bytes = summary_df.to_csv(index=False).encode("utf-8-sig")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ringkasan_batch.csv", csv_bytes)
        zf.writestr("status_georeferensi.csv", pd.DataFrame(georef_rows).to_csv(index=False).encode("utf-8-sig"))
        for it in ok_items:
            stem = Path(it["filename"]).stem
            zf.writestr(f"mask/{stem}_mask.png", image_to_png_bytes(it["mask_img"]))
            zf.writestr(f"overlay/{stem}_overlay.png", image_to_png_bytes(it["overlay_img"]))
    zip_buf.seek(0)

    study_gdf, _ = load_study_areas_gdf()
    pdf_buf = generate_batch_report_pdf(
        results=items,
        threshold=threshold,
        px_size=px_size_input if px_size_input > 0 else None,
        region=region,
        study_gdf=study_gdf,
    )

    d1, d2, d3, d4 = st.columns(4, gap="medium")
    with d1:
        st.download_button(
            "Unduh Ringkasan (CSV)",
            data=csv_bytes,
            file_name="ringkasan_batch_longsor.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Unduh Mask & Overlay (ZIP)",
            data=zip_buf.getvalue(),
            file_name="hasil_batch_longsor.zip",
            mime="application/zip",
            type="secondary",
            width="stretch",
        )
    with d3:
        st.download_button(
            "Unduh Laporan Gabungan (PDF)",
            data=pdf_buf.getvalue(),
            file_name="laporan_batch_longsor.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with d4:
        if st.button("Lihat di Peta Interaktif", type="secondary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["peta"])
else:
    st.info("Unggah beberapa citra di atas lalu klik tombol Proses untuk memulai analisis batch.")

render_disclaimer(include_other_region_warning=(region == "Wilayah lain"))
