"""Tampilan hasil deteksi dan ekspor untuk satu citra atau beberapa citra."""

from __future__ import annotations

import io
import zipfile
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import PALETTE
from core.geo_check import GEOREF_STATUS_LABELS
from core.geo_export import (
    export_polygons_csv_bytes,
    export_polygons_geojson_bytes,
    export_polygons_kml_bytes,
    export_polygons_shapefile_zip_bytes,
    extract_detection_polygons,
)
from core.geo_utils import load_study_areas_gdf
from core.inference import create_heatmap_bytes, image_to_png_bytes
from core.report import generate_batch_report_pdf, generate_single_report_pdf
from core.ui import apply_minimal_plotly_layout, render_georef_panel, render_metric_card


def render_single_result(result: dict[str, Any], threshold: float, region: str) -> None:
    orig_img = result["orig_img"]
    prob_orig = result["prob"]
    georef = result["georef"]
    filename = result["filename"]
    effective_px_size = result["px_size"]
    mask_orig = result["mask"]
    stats = result["stats"]
    mask_img = result["mask_img"]
    overlay_img = result["overlay_img"]

    render_georef_panel(georef)
    st.caption(
        f"Berkas aktif: **{filename}**  |  Ukuran asli: **{orig_img.width} x {orig_img.height} px**"
        + (f"  |  Resolusi aktif: **{effective_px_size:.2f} m/px**" if effective_px_size else "")
    )

    # Empat panel visualisasi (grid 2x2)
    if "heatmap" not in result:
        result["heatmap"] = create_heatmap_bytes(prob_orig)

    row1_col1, row1_col2 = st.columns(2, gap="medium")
    with row1_col1:
        st.markdown("**1. Citra Asli (RGB)**")
        st.image(orig_img, width="stretch")
    with row1_col2:
        st.markdown(f"**2. Mask Prediksi (Threshold {threshold:.2f})**")
        st.image(mask_img, width="stretch")

    row2_col1, row2_col2 = st.columns(2, gap="medium")
    with row2_col1:
        st.markdown("**3. Overlay Merah Transparan (45%)**")
        st.image(overlay_img, width="stretch")
    with row2_col2:
        st.markdown("**4. Heatmap Probabilitas Sigmoid**")
        st.image(result["heatmap"], width="stretch")

    # Kartu statistik
    st.subheader("Statistik Deteksi")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_metric_card("Area Longsor", f"{stats['landslide_pct']:.2f}%")
    with c2:
        render_metric_card(
            "Jumlah Piksel Longsor",
            f"{stats['landslide_pixels']:,}",
            subtitle=f"dari {stats['total_pixels']:,} piksel",
        )
    with c3:
        luas_val = f"{stats['area_ha']:.2f} ha" if stats["area_ha"] is not None else "-"
        luas_sub = (
            f"{stats['area_m2']:,.0f} m²"
            if stats["area_m2"] is not None
            else "Isi resolusi di Parameter Deteksi"
        )
        render_metric_card("Estimasi Luas", luas_val, subtitle=luas_sub)
    with c4:
        render_metric_card("Jumlah Blob Longsor", str(stats["blob_count"]), subtitle="Komponen terhubung")

    # Ekspor Raster, Poligon Vektor, & Laporan PDF
    st.subheader("Ekspor Raster & Laporan")
    stem = Path(filename).stem
    study_gdf, _ = load_study_areas_gdf()

    make_pdf = partial(
        generate_single_report_pdf,
        filename=filename,
        orig_img=orig_img,
        prob=prob_orig,
        mask=mask_orig,
        stats=stats,
        threshold=threshold,
        px_size=effective_px_size,
        region=region,
        study_gdf=study_gdf,
        georef=georef,
    )

    dl1, dl2, dl3, dl4 = st.columns(4, gap="medium")
    with dl1:
        st.download_button(
            label="Unduh Overlay (PNG)",
            on_click="ignore",
            data=partial(image_to_png_bytes, overlay_img),
            file_name=f"{stem}_overlay.png",
            mime="image/png",
            type="secondary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Unduh Mask (PNG)",
            on_click="ignore",
            data=partial(image_to_png_bytes, mask_img),
            file_name=f"{stem}_mask.png",
            mime="image/png",
            type="secondary",
            width="stretch",
        )
    with dl3:
        st.download_button(
            label="Unduh Laporan (PDF)",
            on_click="ignore",
            data=make_pdf,
            file_name=f"laporan_{stem}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with dl4:
        if st.button("Buka di Peta Interaktif", type="secondary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["peta"])

    # Ekspor Poligon Vektor (EPSG:4326 untuk georeferenced; koordinat piksel untuk non-georef)
    st.subheader("Ekspor Poligon Deteksi")
    poly_gdf, is_wgs84 = extract_detection_polygons(
        mask_orig, georef, filename=filename, px_size_manual=effective_px_size
    )
    if poly_gdf.empty:
        st.info("Tidak ada area longsor terdeteksi pada threshold saat ini untuk diekspor sebagai poligon.")
    else:
        if is_wgs84:
            st.caption(
                "Koordinat poligon diekspor dalam **EPSG:4326** dengan luas (ha) dihitung dari resolusi sebenarnya."
            )
            e1, e2, e3, e4 = st.columns(4, gap="medium")
            with e1:
                st.download_button(
                    "Unduh GeoJSON",
                    on_click="ignore",
                    data=partial(export_polygons_geojson_bytes, poly_gdf, is_wgs84=True),
                    file_name=f"{stem}_longsor.geojson",
                    mime="application/geo+json",
                    type="secondary",
                    width="stretch",
                )
            with e2:
                st.download_button(
                    "Unduh Shapefile (ZIP)",
                    on_click="ignore",
                    data=partial(export_polygons_shapefile_zip_bytes, poly_gdf, stem=stem, is_wgs84=True),
                    file_name=f"{stem}_shapefile.zip",
                    mime="application/zip",
                    type="secondary",
                    width="stretch",
                )
            with e3:
                st.download_button(
                    "Unduh KML",
                    on_click="ignore",
                    data=partial(export_polygons_kml_bytes, poly_gdf, title=filename),
                    file_name=f"{stem}_longsor.kml",
                    mime="application/vnd.google-earth.kml+xml",
                    type="secondary",
                    width="stretch",
                )
            with e4:
                st.download_button(
                    "Unduh CSV Atribut",
                    on_click="ignore",
                    data=partial(export_polygons_csv_bytes, poly_gdf),
                    file_name=f"{stem}_poligon_atribut.csv",
                    mime="text/csv",
                    type="secondary",
                    width="stretch",
                )
        else:
            st.warning(
                "Citra tidak bergeoreferensi piksel penuh — poligon di bawah diekspor dalam **koordinat piksel** "
                "(bukan koordinat geografis dunia nyata)."
            )
            e1, e2, e3 = st.columns(3, gap="medium")
            with e1:
                st.download_button(
                    "Unduh GeoJSON (Piksel)",
                    on_click="ignore",
                    data=partial(export_polygons_geojson_bytes, poly_gdf, is_wgs84=False),
                    file_name=f"{stem}_piksel.geojson",
                    mime="application/geo+json",
                    type="secondary",
                    width="stretch",
                )
            with e2:
                st.download_button(
                    "Unduh Shapefile (Piksel ZIP)",
                    on_click="ignore",
                    data=partial(export_polygons_shapefile_zip_bytes, poly_gdf, stem=stem, is_wgs84=False),
                    file_name=f"{stem}_piksel_shapefile.zip",
                    mime="application/zip",
                    type="secondary",
                    width="stretch",
                )
            with e3:
                st.download_button(
                    "Unduh CSV Atribut (Piksel)",
                    on_click="ignore",
                    data=partial(export_polygons_csv_bytes, poly_gdf),
                    file_name=f"{stem}_piksel_atribut.csv",
                    mime="text/csv",
                    type="secondary",
                    width="stretch",
                )


def _batch_zip(csv_bytes: bytes, georef_rows: list[dict], ok_items: list[dict]) -> bytes:
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ringkasan_batch.csv", csv_bytes)
        zf.writestr("status_georeferensi.csv", pd.DataFrame(georef_rows).to_csv(index=False).encode("utf-8-sig"))
        for it in ok_items:
            stem = Path(it["filename"]).stem
            zf.writestr(f"mask/{stem}_mask.png", image_to_png_bytes(it["mask_img"]))
            zf.writestr(f"overlay/{stem}_overlay.png", image_to_png_bytes(it["overlay_img"]))
    return zip_buf.getvalue()


def render_batch_results(
    items: list[dict[str, Any]], threshold: float, px_size_input: float, region: str
) -> None:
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
                    with st.expander(f"Detail: {it['filename']}", on_change="rerun") as detail:
                        if not detail.open:
                            continue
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

    make_zip = partial(_batch_zip, csv_bytes, georef_rows, [item.copy() for item in ok_items])
    study_gdf, _ = load_study_areas_gdf()
    make_pdf = partial(
        generate_batch_report_pdf,
        results=[item.copy() for item in items],
        threshold=threshold,
        px_size=px_size_input if px_size_input > 0 else None,
        region=region,
        study_gdf=study_gdf,
    )

    d1, d2, d3, d4 = st.columns(4, gap="medium")
    with d1:
        st.download_button(
            "Unduh Ringkasan (CSV)",
            on_click="ignore",
            data=csv_bytes,
            file_name="ringkasan_batch_longsor.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Unduh Mask & Overlay (ZIP)",
            on_click="ignore",
            data=make_zip,
            file_name="hasil_batch_longsor.zip",
            mime="application/zip",
            type="secondary",
            width="stretch",
        )
    with d3:
        st.download_button(
            "Unduh Laporan Gabungan (PDF)",
            on_click="ignore",
            data=make_pdf,
            file_name="laporan_batch_longsor.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with d4:
        if st.button("Lihat di Peta Interaktif", type="secondary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["peta"])
