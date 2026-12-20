"""Deteksi longsor dengan satu area unggah untuk citra dan berkas georeferensi."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from core.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DEFAULT_THRESHOLD,
    MAX_BATCH_FILES,
    MAX_SINGLE_UPLOAD_MB,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    REGION_OPTIONS,
    THRESHOLD_STEP,
)
from core.inference import (
    compute_stats,
    create_mask_image,
    create_overlay_image,
    load_model_safe,
    predict_prob,
    resize_prob,
    to_mask,
    validate_and_load_image,
)
from core.ui import render_disclaimer, render_georef_panel, render_input_guidance, render_page_header

COMPANION_EXTENSIONS = (".tfw", ".tifw", ".wld", ".jgw", ".pgw", ".prj")


def clear_detection() -> None:
    # Koordinat manual terkait nama berkas dan tidak boleh terbawa ke unggahan baru.
    for key in ("detection_results", "user_none_coords", "last_none_csv_sig"):
        st.session_state.pop(key, None)


def analyze_images(images, companions, preview=None) -> list[dict[str, Any]]:
    from core.geo_check import inspect_georef
    from core.geo_utils import load_study_areas_gdf

    model, error = load_model_safe()
    if model is None:
        st.error(error or "Model U-Net belum tersedia.")
        return []

    study_gdf, _ = load_study_areas_gdf()
    total = len(images)
    progress = st.progress(0) if total > 1 else None
    items = []
    for index, upload in enumerate(images):
        if progress:
            progress.progress(index / total, text=f"Memproses {index + 1} dari {total} · {upload.name}")
        georef = {"status": "invalid"}
        try:
            data = upload.getvalue()
            georef = inspect_georef(data, upload.name, companion_files=companions or None, study_gdf=study_gdf)
            if georef["status"] == "invalid":
                raise ValueError(georef.get("keterangan") or "Berkas citra tidak valid.")
            image = preview
            if image is None:
                image, _ = validate_and_load_image(data, upload.name, max_mb=MAX_SINGLE_UPLOAD_MB)

            prob = predict_prob(image, model=model, resize_to_original=False)
            shape = (image.height, image.width)
            items.append({
                "filename": upload.name,
                "status": "Berhasil",
                "orig_img": image,
                "orig_hw": shape,
                "size_str": f"{image.width}x{image.height}",
                "prob_256": prob,
                "prob": resize_prob(prob, shape),
                "georef": georef,
            })
        except Exception as exc:
            # Satu citra rusak tidak membatalkan analisis citra lainnya.
            items.append({"filename": upload.name, "status": "Gagal", "error": str(exc), "georef": georef})

    if progress:
        progress.progress(1.0, text=f"Selesai memproses {total} citra.")
    return items


def update_visuals(item: dict[str, Any], threshold: float, resolution: float) -> None:
    """Hitung ulang mask dan statistik dari probabilitas tanpa inferensi ulang."""
    georef = item["georef"]
    px_size = resolution or (georef.get("pixel_size_m") if georef["status"] == "georeferenced" else None)
    if item.get("visual_params") == (threshold, px_size):
        return
    mask = to_mask(item["prob_256"], thr=threshold, output_shape=item["orig_hw"])
    stats = compute_stats(mask, px_size=px_size)
    item.update(
        visual_params=(threshold, px_size),
        px_size=px_size,
        mask=mask,
        stats=stats,
        overlay_img=create_overlay_image(item["orig_img"], mask),
        mask_img=create_mask_image(mask),
    )
    if georef["status"] in ("georeferenced", "exif_gps") and georef.get("center_lat") is not None:
        item["marker"] = {
            "filename": item["filename"],
            "lat": georef["center_lat"],
            "lon": georef["center_lon"],
            "landslide_pct": stats["landslide_pct"],
        }


render_page_header(
    "Deteksi Longsor",
    f"Unggah satu citra untuk melihat hasil secara rinci atau pilih hingga {MAX_BATCH_FILES} citra sekaligus untuk membandingkan hasil.",
    badge="Analisis citra • U-Net",
)

uploads = st.file_uploader(
    f"Pilih satu atau beberapa citra JPG, PNG, atau TIFF (maks. {MAX_SINGLE_UPLOAD_MB} MB per berkas)",
    type=[ext.lstrip(".") for ext in (*ALLOWED_IMAGE_EXTENSIONS, *COMPANION_EXTENSIONS)],
    max_upload_size=MAX_SINGLE_UPLOAD_MB,
    accept_multiple_files=True,
    key="detection_uploads",
    on_change=clear_detection,
)
st.caption("Berkas koordinat (.tfw, .tifw, .wld, .jgw, .pgw, .prj) bisa diunggah bersama citra dengan nama dasar yang sama.")

with st.expander("Parameter Deteksi", icon=":material/tune:"):
    probability, resolution, location = st.columns(3, gap="medium")
    threshold = probability.slider(
        "Threshold Probabilitas",
        min_value=MIN_THRESHOLD,
        max_value=MAX_THRESHOLD,
        value=float(st.session_state.get("detection_threshold", DEFAULT_THRESHOLD)),
        step=THRESHOLD_STEP,
        help="Piksel dengan probabilitas >= threshold diklasifikasikan sebagai longsor.",
    )
    st.session_state["detection_threshold"] = threshold

    px_size_input = resolution.number_input(
        "Resolusi Piksel (meter/piksel)",
        min_value=0.0,
        max_value=1000.0,
        value=float(st.session_state.get("detection_px_size", 0.0)),
        step=0.5,
        format="%.2f",
        help="Opsional. Jika kosong (0.00), resolusi GeoTIFF asli akan dipakai otomatis bila tersedia.",
    )
    st.session_state["detection_px_size"] = px_size_input

    region = location.selectbox(
        "Wilayah Citra",
        options=REGION_OPTIONS,
        index=REGION_OPTIONS.index(st.session_state.get("detection_region", REGION_OPTIONS[0])),
    )
    st.session_state["detection_region"] = region

with st.expander("Panduan Input Citra", icon=":material/help_outline:"):
    render_input_guidance()

images = [file for file in uploads if Path(file.name).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS]
companions = {
    file.name: file.getvalue() for file in uploads if Path(file.name).suffix.lower() in COMPANION_EXTENSIONS
}
count = len(images)
results = st.session_state.get("detection_results", [])

if uploads and not count:
    st.warning("Tambahkan minimal satu citra untuk melengkapi berkas koordinat.")
elif count > MAX_BATCH_FILES:
    st.error(f"Ada {count} citra. Kurangi jumlahnya hingga maksimal {MAX_BATCH_FILES} citra.")
elif count and not results:
    preview = None
    if count == 1:
        upload = images[0]
        try:
            preview, _ = validate_and_load_image(upload.getvalue(), upload.name, max_mb=MAX_SINGLE_UPLOAD_MB)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        thumbnail, action = st.columns([1, 2], gap="medium", vertical_alignment="center")
        thumbnail.image(preview, caption="Pratinjau citra", width="stretch")
        action.subheader("Deteksi satu citra")
        action.write(f"{upload.name} · {preview.width} × {preview.height} piksel")
    else:
        st.subheader(f"Deteksi {count} citra")
        st.dataframe(
            [{"Berkas": file.name, "Ukuran (KB)": round(file.size / 1024, 1)} for file in images],
            width="stretch", hide_index=True,
        )
        action = st.container()

    action.caption(f"Wilayah pilihan: {region} · Threshold: {threshold:.2f}")
    label = "Proses Citra" if count == 1 else f"Proses {count} Citra"
    if action.button(label, type="primary", icon=":material/image_search:"):
        with st.spinner("Menganalisis citra dengan U-Net..."):
            results = analyze_images(images, companions, preview)
        if results:
            st.session_state["detection_results"] = results

if results:
    from core.detection_views import render_batch_results, render_single_result

    if not uploads:
        st.subheader("Hasil analisis terakhir")
        st.button("Hapus hasil", on_click=clear_detection)
    for item in results:
        if item["status"] == "Berhasil":
            update_visuals(item, threshold, px_size_input)
    if len(results) > 1:
        render_batch_results(results, threshold, px_size_input, region)
    elif results[0]["status"] == "Berhasil":
        render_single_result(results[0], threshold, region)
    else:
        render_georef_panel(results[0]["georef"])
        st.error(results[0]["error"])
        st.button("Coba lagi", on_click=clear_detection)

render_disclaimer(include_other_region_warning=(region == "Wilayah lain"))
