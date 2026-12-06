"""Halaman 2: Deteksi Tunggal — cek georeferensi otomatis, 4 panel hasil, ekspor poligon, dan PDF."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from core.config import (
    DEFAULT_THRESHOLD,
    MAX_SINGLE_UPLOAD_MB,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    REGION_OPTIONS,
    THRESHOLD_STEP,
)
from core.geo_check import inspect_georef
from core.geo_export import (
    export_polygons_csv_bytes,
    export_polygons_geojson_bytes,
    export_polygons_kml_bytes,
    export_polygons_shapefile_zip_bytes,
    extract_detection_polygons,
)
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
from core.report import generate_single_report_pdf
from core.ui import (
    render_disclaimer,
    render_georef_panel,
    render_input_guidance,
    render_metric_card,
    render_page_header,
)

render_page_header(
    "Deteksi Tunggal",
    "Unggah satu citra satelit atau udara (JPG, PNG, TIF/TIFF, maks. 20 MB) untuk mendeteksi area longsor.",
    badge="Analisis Citra Tunggal",
)

# Kontrol parameter di sidebar
with st.sidebar:
    st.subheader("Parameter Deteksi")
    threshold = st.slider(
        "Threshold Probabilitas",
        min_value=MIN_THRESHOLD,
        max_value=MAX_THRESHOLD,
        value=float(st.session_state.get("single_threshold", DEFAULT_THRESHOLD)),
        step=THRESHOLD_STEP,
        help="Piksel dengan probabilitas >= threshold diklasifikasikan sebagai longsor.",
    )
    st.session_state["single_threshold"] = threshold

    px_size_input = st.number_input(
        "Resolusi Piksel (meter/piksel)",
        min_value=0.0,
        max_value=1000.0,
        value=float(st.session_state.get("single_px_size", 0.0)),
        step=0.5,
        format="%.2f",
        help="Opsional. Jika kosong (0.00), resolusi GeoTIFF asli akan dipakai otomatis bila tersedia.",
    )
    st.session_state["single_px_size"] = px_size_input

    region = st.selectbox(
        "Wilayah Citra",
        options=REGION_OPTIONS,
        index=REGION_OPTIONS.index(st.session_state.get("single_region", REGION_OPTIONS[0])),
    )
    st.session_state["single_region"] = region

with st.expander("Panduan Input Citra", expanded=False):
    render_input_guidance()

model, model_err = load_model_safe()
if model_err:
    st.error(model_err)

uploaded_file = st.file_uploader(
    "Pilih berkas citra (JPG, JPEG, PNG, TIF, TIFF — maksimal 20 MB)",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
    accept_multiple_files=False,
)

with st.expander("Opsional: Unggah file pendamping georeferensi (.tfw, .tifw, .wld, .prj)", expanded=False):
    companion_uploads = st.file_uploader(
        "Pilih file pendamping bila citra menggunakan world file terpisah",
        type=["tfw", "tifw", "wld", "prj"],
        accept_multiple_files=True,
        key="single_companion_uploader",
    )

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    companion_map = {uf.name: uf.getvalue() for uf in (companion_uploads or [])}
    comp_sig = "|".join(f"{k}:{len(v)}" for k, v in sorted(companion_map.items()))
    file_sig = hashlib.sha256(file_bytes).hexdigest() + f"::{uploaded_file.name}::{comp_sig}"

    existing = st.session_state.get("single_result")
    need_inference = (existing is None) or (existing.get("signature") != file_sig)

    if need_inference:
        # Pemeriksaan georeferensi ringan dijalankan sekali per file
        study_gdf, _ = load_study_areas_gdf()
        georef = inspect_georef(
            file_bytes,
            uploaded_file.name,
            companion_files=companion_map or None,
            study_gdf=study_gdf,
        )

        if georef["status"] == "invalid":
            render_georef_panel(georef)
            st.error(georef.get("keterangan") or "Berkas citra tidak valid.")
            st.stop()

        try:
            orig_img, geo_meta = validate_and_load_image(
                file_bytes=file_bytes,
                filename=uploaded_file.name,
                max_mb=MAX_SINGLE_UPLOAD_MB,
            )
        except ValueError as err:
            st.error(str(err))
            st.stop()

        if model is None:
            st.error("Inferensi tidak dapat dijalankan karena model gagal dimuat.")
            st.stop()

        with st.spinner("Menjalankan inferensi model U-Net pada citra..."):
            prob_256 = predict_prob(orig_img, model=model, resize_to_original=False)
            orig_hw = (orig_img.height, orig_img.width)
            prob_orig = resize_prob(prob_256, orig_hw)

        # Sinkronkan geo_meta dari hasil inspect_georef agar world file & validasi tetap konsisten
        if georef["status"] == "georeferenced" and georef.get("bounds_wgs84"):
            bw = georef["bounds_wgs84"]
            geo_meta = {
                **geo_meta,
                "is_georeferenced": True,
                "crs": georef["crs"],
                "bounds_wgs84": ((bw[1], bw[0]), (bw[3], bw[2])),
            }
        else:
            geo_meta = {**geo_meta, "is_georeferenced": False, "bounds_wgs84": None}

        st.session_state["single_result"] = {
            "signature": file_sig,
            "filename": uploaded_file.name,
            "orig_img": orig_img,
            "prob_256": prob_256,
            "prob": prob_orig,
            "orig_hw": orig_hw,
            "geo_meta": geo_meta,
            "georef": georef,
        }

result = st.session_state.get("single_result")

if result is not None:
    orig_img = result["orig_img"]
    prob_256 = result["prob_256"]
    prob_orig = result["prob"]
    orig_hw = result["orig_hw"]
    georef = result["georef"]
    filename = result["filename"]

    # Gunakan resolusi asli GeoTIFF otomatis jika input manual 0.00
    effective_px_size = (
        px_size_input
        if px_size_input > 0
        else (georef.get("pixel_size_m") if georef.get("status") == "georeferenced" else None)
    )

    # Panel Info Georeferensi dengan lencana status
    render_georef_panel(georef)

    # Hitung ulang mask (NEAREST dari 256x256 -> ukuran asli) & statistik
    mask_orig = to_mask(prob_256, thr=threshold, output_shape=orig_hw)
    stats = compute_stats(mask_orig, px_size=effective_px_size)

    result["mask"] = mask_orig
    result["stats"] = stats
    result["threshold"] = threshold
    result["px_size"] = effective_px_size
    result["region"] = region

    st.caption(
        f"Berkas aktif: **{filename}**  |  Ukuran asli: **{orig_img.width} x {orig_img.height} px**"
        + (f"  |  Resolusi aktif: **{effective_px_size:.2f} m/px**" if effective_px_size else "")
    )

    # Empat panel visualisasi (grid 2x2)
    mask_img = create_mask_image(mask_orig)
    overlay_img = create_overlay_image(orig_img, mask_orig)
    heatmap_bytes = create_heatmap_bytes(prob_orig)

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
        st.image(heatmap_bytes, width="stretch")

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
            else "Isi resolusi piksel di sidebar"
        )
        render_metric_card("Estimasi Luas", luas_val, subtitle=luas_sub)
    with c4:
        render_metric_card("Jumlah Blob Longsor", str(stats["blob_count"]), subtitle="Komponen terhubung")

    # Ekspor Raster, Poligon Vektor, & Laporan PDF
    st.subheader("Ekspor Raster & Laporan")
    stem = Path(filename).stem
    overlay_png = image_to_png_bytes(overlay_img)
    mask_png = image_to_png_bytes(mask_img)
    study_gdf, _ = load_study_areas_gdf()

    pdf_buf = generate_single_report_pdf(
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
            data=overlay_png,
            file_name=f"{stem}_overlay.png",
            mime="image/png",
            type="secondary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Unduh Mask (PNG)",
            data=mask_png,
            file_name=f"{stem}_mask.png",
            mime="image/png",
            type="secondary",
            width="stretch",
        )
    with dl3:
        st.download_button(
            label="Unduh Laporan (PDF)",
            data=pdf_buf.getvalue(),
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
                    data=export_polygons_geojson_bytes(poly_gdf, is_wgs84=True),
                    file_name=f"{stem}_longsor.geojson",
                    mime="application/geo+json",
                    type="secondary",
                    width="stretch",
                )
            with e2:
                st.download_button(
                    "Unduh Shapefile (ZIP)",
                    data=export_polygons_shapefile_zip_bytes(poly_gdf, stem=stem, is_wgs84=True),
                    file_name=f"{stem}_shapefile.zip",
                    mime="application/zip",
                    type="secondary",
                    width="stretch",
                )
            with e3:
                st.download_button(
                    "Unduh KML",
                    data=export_polygons_kml_bytes(poly_gdf, title=filename),
                    file_name=f"{stem}_longsor.kml",
                    mime="application/vnd.google-earth.kml+xml",
                    type="secondary",
                    width="stretch",
                )
            with e4:
                st.download_button(
                    "Unduh CSV Atribut",
                    data=export_polygons_csv_bytes(poly_gdf),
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
                    data=export_polygons_geojson_bytes(poly_gdf, is_wgs84=False),
                    file_name=f"{stem}_piksel.geojson",
                    mime="application/geo+json",
                    type="secondary",
                    width="stretch",
                )
            with e2:
                st.download_button(
                    "Unduh Shapefile (Piksel ZIP)",
                    data=export_polygons_shapefile_zip_bytes(poly_gdf, stem=stem, is_wgs84=False),
                    file_name=f"{stem}_piksel_shapefile.zip",
                    mime="application/zip",
                    type="secondary",
                    width="stretch",
                )
            with e3:
                st.download_button(
                    "Unduh CSV Atribut (Piksel)",
                    data=export_polygons_csv_bytes(poly_gdf),
                    file_name=f"{stem}_piksel_atribut.csv",
                    mime="text/csv",
                    type="secondary",
                    width="stretch",
                )
else:
    st.info("Silakan unggah sebuah citra di atas untuk memulai deteksi longsor.")

render_disclaimer(include_other_region_warning=(region == "Wilayah lain"))
