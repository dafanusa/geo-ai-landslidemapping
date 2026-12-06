"""Pengujian unit dan integrasi ringan untuk modul inferensi, metrik, geospasial, dan laporan PDF."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import from_origin

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import IMG_SIZE, get_history_csv_path, get_metrics_csv_path, get_model_path  # noqa: E402
from core.geo_utils import (  # noqa: E402
    CENTROID_SOURCE_LABEL,
    DUPLICATE_LOCATION_WARNING,
    apply_coord_csv_to_df,
    bounds_from_center_and_width,
    build_initial_batch_coord_df,
    build_interactive_map,
    evaluate_batch_coord_df,
    generate_coord_csv_template,
    infer_region_from_filename,
    load_study_areas_gdf,
    parse_coord_csv,
    validate_manual_bbox,
)
from core.inference import (  # noqa: E402
    compute_sample_metrics,
    compute_stats,
    predict_prob,
    preprocess,
    to_mask,
    validate_and_load_image,
)
from core.metrics import load_eval_metrics, load_training_history  # noqa: E402
from core.report import generate_batch_report_pdf, generate_single_report_pdf  # noqa: E402


class _DummyModel:
    """Model tiruan untuk menguji alur predict_prob tanpa bergantung pada bobot berat."""

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert x.shape == (1, IMG_SIZE, IMG_SIZE, 3)
        prob = np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
        prob[0, 32:96, 32:96, 0] = 0.85
        prob[0, 128:160, 128:160, 0] = 0.40
        return prob


def test_preprocess_variants() -> None:
    rgb = Image.fromarray(np.full((512, 384, 3), 255, dtype=np.uint8), mode="RGB")
    gray = Image.fromarray(np.full((300, 300), 128, dtype=np.uint8), mode="L")
    rgba = Image.fromarray(np.full((200, 250, 4), 200, dtype=np.uint8), mode="RGBA")
    arr_2d = np.zeros((128, 128), dtype=np.uint8)

    for sample in (rgb, gray, rgba, arr_2d):
        out = preprocess(sample)
        assert out.shape == (1, IMG_SIZE, IMG_SIZE, 3)
        assert out.dtype == np.float32
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0

    out_rgb = preprocess(rgb)
    assert np.allclose(out_rgb, 1.0, atol=1e-5)


def test_predict_prob_and_to_mask_resizing() -> None:
    dummy = _DummyModel()
    img = Image.new("RGB", (512, 384), color=(120, 130, 110))

    prob_orig = predict_prob(img, model=dummy, resize_to_original=True)
    assert prob_orig.shape == (384, 512)
    assert prob_orig.dtype == np.float32
    assert 0.0 <= float(prob_orig.min()) <= float(prob_orig.max()) <= 1.0

    prob_256 = predict_prob(img, model=dummy, resize_to_original=False)
    assert prob_256.shape == (IMG_SIZE, IMG_SIZE)

    mask_orig = to_mask(prob_256, thr=0.5, output_shape=(384, 512))
    assert mask_orig.shape == (384, 512)
    assert mask_orig.dtype == np.uint8
    assert set(np.unique(mask_orig).tolist()).issubset({0, 1})
    assert int(mask_orig.sum()) > 0

    mask_high_thr = to_mask(prob_256, thr=0.90, output_shape=(384, 512))
    assert int(mask_high_thr.sum()) == 0


def test_compute_stats_blobs_and_area() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:20, 10:20] = 1  # 100 piksel (blob 1)
    mask[50:55, 50:55] = 1  # 25 piksel (blob 2)

    stats_no_px = compute_stats(mask, px_size=None)
    assert stats_no_px["total_pixels"] == 10_000
    assert stats_no_px["landslide_pixels"] == 125
    assert pytest.approx(stats_no_px["landslide_pct"], rel=1e-5) == 1.25
    assert stats_no_px["blob_count"] == 2
    assert stats_no_px["area_m2"] is None
    assert stats_no_px["area_ha"] is None

    stats_with_px = compute_stats(mask, px_size=2.0)
    # 125 piksel * (2m * 2m) = 500 m2 = 0.05 ha
    assert pytest.approx(stats_with_px["area_m2"], rel=1e-6) == 500.0
    assert pytest.approx(stats_with_px["area_ha"], rel=1e-6) == 0.05


def test_validate_and_load_image_rejects_invalid_and_reads_multiband_tiff() -> None:
    with pytest.raises(ValueError):
        validate_and_load_image(b"bukan gambar", "teks.txt")

    with pytest.raises(ValueError):
        validate_and_load_image(b"not-a-valid-png", "rusak.png")

    png_buf = io.BytesIO()
    Image.new("L", (64, 64), color=180).save(png_buf, format="PNG")
    with pytest.raises(ValueError):
        validate_and_load_image(png_buf.getvalue(), "terlalu_besar.png", max_mb=0.00001)

    loaded_gray, meta_gray = validate_and_load_image(png_buf.getvalue(), "gray.png")
    assert loaded_gray.mode == "RGB"
    assert loaded_gray.size == (64, 64)
    assert meta_gray["is_georeferenced"] is False

    # Uji GeoTIFF 4-band uint16 dengan CRS EPSG:4326
    tif_buf = io.BytesIO()
    arr_u16 = np.full((4, 32, 32), 2048, dtype=np.uint16)
    with rasterio.open(
        tif_buf,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_origin(116.30, -8.30, 0.0001, 0.0001),
    ) as dst:
        dst.write(arr_u16)

    loaded_tif, meta_tif = validate_and_load_image(tif_buf.getvalue(), "contoh.tif")
    assert loaded_tif.mode == "RGB"
    assert loaded_tif.size == (32, 32)
    assert meta_tif["is_georeferenced"] is True
    assert meta_tif["band_count"] == 4
    assert meta_tif["bounds_wgs84"] is not None


def test_flexible_metrics_and_history_parsers(tmp_path: Path) -> None:
    # Format panjang dengan kolom index tanpa nama
    csv_long = tmp_path / "metrics_long.csv"
    csv_long.write_text(",metric_name,score\n0,Precision,0.72\n1,Recall,0.68\n", encoding="utf-8")
    parsed_long = load_eval_metrics(csv_long)
    assert parsed_long is not None
    assert list(parsed_long.columns) == ["Metrik", "Nilai"]
    assert len(parsed_long) == 2

    # Format lebar 1 baris
    csv_wide = tmp_path / "metrics_wide.csv"
    csv_wide.write_text("Unnamed: 0,Dice,IoU\n0,0.65,0.48\n", encoding="utf-8")
    parsed_wide = load_eval_metrics(csv_wide)
    assert parsed_wide is not None
    assert set(parsed_wide["Metrik"]) == {"Dice", "IoU"}

    # File tidak ada -> None tanpa crash
    assert load_eval_metrics(tmp_path / "tidak_ada.csv") is None
    assert load_training_history(tmp_path / "tidak_ada_hist.csv") is None

    # Uji file aktual pada repositori jika tersedia
    real_metrics = load_eval_metrics(get_metrics_csv_path())
    if get_metrics_csv_path() is not None:
        assert real_metrics is not None and not real_metrics.empty

    real_hist = load_training_history(get_history_csv_path())
    if get_history_csv_path() is not None:
        assert real_hist is not None and "loss" in real_hist.columns


def test_geo_manual_bounds_and_pdf_generation() -> None:
    bounds = bounds_from_center_and_width(-8.35, 116.35, 500.0, 512, 512)
    (south, west), (north, east) = bounds
    assert south < -8.35 < north
    assert west < 116.35 < east

    bbox = validate_manual_bbox(-8.40, 116.30, -8.30, 116.40)
    assert bbox == ((-8.40, 116.30), (-8.30, 116.40))

    img = Image.new("RGB", (64, 64), color=(80, 110, 90))
    prob = np.full((64, 64), 0.7, dtype=np.float32)
    mask = to_mask(prob, 0.5)
    stats = compute_stats(mask, px_size=1.0)

    single_pdf = generate_single_report_pdf(
        filename="uji.tif",
        orig_img=img,
        prob=prob,
        mask=mask,
        stats=stats,
        threshold=0.5,
        px_size=1.0,
        region="Lombok",
        bounds=bounds,
        coord_note="Perkiraan posisi uji.",
    )
    assert single_pdf.getvalue().startswith(b"%PDF-")

    batch_pdf = generate_batch_report_pdf(
        results=[
            {
                "filename": "uji.tif",
                "status": "Berhasil",
                "orig_img": img,
                "prob": prob,
                "mask": mask,
                "stats": stats,
                "size_str": "64x64",
                "marker": {
                    "filename": "uji.tif",
                    "lat": -8.35,
                    "lon": 116.35,
                    "landslide_pct": stats["landslide_pct"],
                },
            },
            {"filename": "rusak.txt", "status": "Gagal", "error": "Bukan gambar"},
        ],
        threshold=0.5,
        px_size=1.0,
        region="Wilayah lain",
    )
    assert batch_pdf.getvalue().startswith(b"%PDF-")


def test_sample_metrics_calculation() -> None:
    gt = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    pr = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    res = compute_sample_metrics(gt, pr)
    assert pytest.approx(res["precision"], rel=1e-6) == 1.0
    assert pytest.approx(res["recall"], rel=1e-6) == 0.5
    assert pytest.approx(res["iou"], rel=1e-6) == 0.5
    assert pytest.approx(res["dice"], rel=1e-6) == 2.0 / 3.0


def test_real_model_smoke_if_present() -> None:
    model_path = get_model_path()
    if not model_path.is_file():
        pytest.skip("Berkas model tidak tersedia untuk uji smoke.")

    import tensorflow as tf

    model = tf.keras.models.load_model(str(model_path), compile=False)
    img = Image.new("RGB", (512, 512), color=(90, 100, 80))
    prob = predict_prob(img, model=model, resize_to_original=True)
    assert prob.shape == (512, 512)
    assert float(prob.min()) >= 0.0
    assert float(prob.max()) <= 1.0


def test_batch_manual_coords_no_guessing_shapely_duplicates_and_csv() -> None:
    study_gdf, _ = load_study_areas_gdf()
    assert study_gdf is not None and not study_gdf.empty

    dummy_items = [
        {
            "filename": "citra_bebas.tif",
            "size_str": "512x512",
            "stats": {"landslide_pct": 4.2, "blob_count": 1, "area_ha": None},
        },
        {
            "filename": "palu0001.tif",
            "size_str": "512x512",
            "stats": {"landslide_pct": 12.5, "blob_count": 3, "area_ha": None},
        },
        {
            "filename": "Palu0002.tif",
            "size_str": "512x512",
            "stats": {"landslide_pct": 25.0, "blob_count": 4, "area_ha": None},
        },
    ]

    init_df = build_initial_batch_coord_df(dummy_items, study_gdf)

    # Semua file non-georef harus kosong (NaN) — dilarang menebak dari nama file Palu/Lombok
    for i in range(len(init_df)):
        assert np.isnan(init_df.loc[i, "Latitude"])
        assert np.isnan(init_df.loc[i, "Longitude"])

    eval_empty, markers_empty, _ = evaluate_batch_coord_df(init_df, dummy_items, study_gdf)
    assert len(markers_empty) == 0

    # Upload CSV koordinat: label 'posisi perkiraan (CSV)', cek duplikat, dan validasi poligon Shapely
    tpl = generate_coord_csv_template(["citra_bebas.tif", "palu0001.tif"])
    assert b"nama_file,lat,lon" in tpl
    csv_upload = (
        b"nama_file,lat,lon\n"
        b"citra_bebas.tif,-8.41,116.38\n"
        b"palu0001.tif,-8.41,116.38\n"
        b"Palu0002.tif,-8.42,116.39\n"
    )
    mapping, csv_warns = parse_coord_csv(csv_upload)
    assert not csv_warns
    applied_df, updated_n = apply_coord_csv_to_df(init_df, mapping)
    assert updated_n == 3
    assert applied_df.loc[0, "Sumber"] == "posisi perkiraan (CSV)"

    eval_df, markers, warnings_list = evaluate_batch_coord_df(applied_df, dummy_items, study_gdf)
    assert DUPLICATE_LOCATION_WARNING in warnings_list
    assert "di luar poligon Palu" in eval_df.loc[1, "Status"]
    # citra_bebas & palu0001 berbagi koordinat (-8.41, 116.38) -> digabung 1 marker; Palu0002 1 marker
    assert len(markers) == 2


def test_map_has_only_esri_satellite_basemap() -> None:
    study_gdf, _ = load_study_areas_gdf()
    fmap = build_interactive_map(study_gdf=study_gdf)
    html_out = fmap.get_root().render()
    assert "World_Imagery" in html_out
    assert "CartoDB" not in html_out
    assert "Peta Terang" not in html_out
