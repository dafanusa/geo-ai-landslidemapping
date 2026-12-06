"""Pengujian unit untuk modul terrain DEM (merge, clip, UTM derivatif, kontur, profil, dan cache)."""

from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.terrain import (  # noqa: E402
    aspect_to_compass,
    compute_detection_slope_overlay,
    compute_elevation_profile,
    determine_utm_crs,
    discover_dem_files_by_region,
    export_terrain_geotiff_bytes,
    extract_contours_geojson,
    load_region_cache,
    process_region_dem,
    sample_terrain_at_point,
    save_region_cache,
)


def _create_synthetic_dem_tiles(tmp_path: Path) -> tuple[Path, gpd.GeoDataFrame]:
    """Buat 2 lembar GeoTIFF DEM uji di Lombok dan 1 poligon shapefile uji."""
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)

    # Poligon uji di Lombok (116.25..116.45, -8.45..-8.25)
    poly = Polygon(
        [
            (116.25, -8.45),
            (116.45, -8.45),
            (116.45, -8.25),
            (116.25, -8.25),
            (116.25, -8.45),
        ]
    )
    study_gdf = gpd.GeoDataFrame(
        [{"nama_wilayah": "Wilayah Studi Lombok", "sumber_shp": "Lombokt.shp", "geometry": poly}],
        crs="EPSG:4326",
    )

    # Lembar 1 (barat: 116.20..116.36) dan Lembar 2 (timur: 116.34..116.50) dengan lereng sintetis
    def _write_tile(path: Path, west: float, north: float, res: float, rows: int, cols: int, base_elev: float) -> None:
        yy, xx = np.mgrid[0:rows, 0:cols]
        elev = (base_elev + yy * 6.5 + xx * 4.2).astype(np.float32)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=rows,
            width=cols,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(west, north, res, res),
            nodata=-9999.0,
        ) as dst:
            dst.write(elev, 1)

    _write_tile(dem_dir / "tile_barat.tif", west=116.20, north=-8.20, res=0.002, rows=140, cols=85, base_elev=100.0)
    _write_tile(dem_dir / "tile_timur.tif", west=116.34, north=-8.20, res=0.002, rows=140, cols=85, base_elev=420.0)
    # Lembar jauh di luar Lombok & Palu (tidak boleh terpilih)
    _write_tile(dem_dir / "tile_jauh.tif", west=105.00, north=-6.00, res=0.002, rows=40, cols=40, base_elev=50.0)

    return dem_dir, study_gdf


def test_discover_utm_process_contours_and_cache(tmp_path: Path) -> None:
    dem_dir, study_gdf = _create_synthetic_dem_tiles(tmp_path)

    # 1. Pemetaan wilayah berdasar tumpang-tindih bounds (bukan nama file)
    mapping = discover_dem_files_by_region(dem_dir, study_gdf)
    assert len(mapping["Lombok"]) == 2
    assert all(p.name != "tile_jauh.tif" for p in mapping["Lombok"])

    # 2. UTM otomatis zona 50S untuk Lombok
    utm_crs = determine_utm_crs(study_gdf)
    assert utm_crs.to_epsg() == 32750

    # 3. Proses merge + clip + derivatif + statistik zonal + PNG
    tdata = process_region_dem("Lombok", mapping["Lombok"], study_gdf, max_display_px=400)
    assert tdata["elevation_png"].startswith(b"\x89PNG")
    assert tdata["hillshade_png"].startswith(b"\x89PNG")
    assert tdata["slope_png"].startswith(b"\x89PNG")
    assert tdata["susceptibility_png"].startswith(b"\x89PNG")

    zs = tdata["zonal_stats"]
    assert zs["utm_crs"] == "EPSG:32750"
    assert zs["luas_total_km2"] > 100.0
    assert zs["elev_max_m"] > zs["elev_min_m"]
    assert len(zs["kelas_lereng"]) == 5
    assert pytest.approx(sum(c["persen"] for c in zs["kelas_lereng"]), rel=1e-3) == 100.0

    # 4. Kontur elevasi GeoJSON
    fc = extract_contours_geojson(tdata["elev_4326"], tdata["transform"], interval=100.0)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) > 0
    assert "elevation" in fc["features"][0]["properties"]

    # 5. Cache round-trip (PNG + metadata.json + terrain_grid.npz)
    cache_root = tmp_path / "dem_cache"
    saved_dir = save_region_cache(tdata, cache_root)
    reloaded = load_region_cache(saved_dir)
    assert reloaded is not None
    assert reloaded["shape"] == tdata["shape"]
    assert reloaded["zonal_stats"]["utm_crs"] == "EPSG:32750"

    # 6. Ekspor GeoTIFF slope
    tif_bytes = export_terrain_geotiff_bytes(reloaded["slope_4326"], reloaded["transform"])
    assert len(tif_bytes) > 100


def test_point_sampling_profile_and_detection_overlay(tmp_path: Path) -> None:
    dem_dir, study_gdf = _create_synthetic_dem_tiles(tmp_path)
    mapping = discover_dem_files_by_region(dem_dir, study_gdf)
    tdata = process_region_dem("Lombok", mapping["Lombok"], study_gdf, max_display_px=400)
    terrain_map = {"Lombok": tdata}

    # Titik di dalam poligon & DEM
    sample_ok = sample_terrain_at_point(-8.35, 116.35, terrain_map, study_gdf)
    assert sample_ok["valid"] is True
    assert sample_ok["region"] == "Lombok"
    assert sample_ok["elev_m"] > 0
    assert aspect_to_compass(0.0) == "Utara"
    assert aspect_to_compass(90.0) == "Timur"

    # Titik di luar wilayah studi -> pesan jelas
    sample_out = sample_terrain_at_point(-1.0, 119.9, terrain_map, study_gdf)
    assert sample_out["valid"] is False
    assert "di luar" in sample_out["message"]

    # Profil elevasi 2 titik (jarak dalam meter)
    prof = compute_elevation_profile(-8.32, 116.30, -8.38, 116.40, terrain_map, num_samples=40)
    assert prof["valid"] is True
    assert prof["total_dist_m"] > 5000.0
    assert len(prof["distances_m"]) == 40

    # Overlay spasial deteksi U-Net bergeoreferensi terhadap kelas lereng
    det_mask = np.zeros((32, 32), dtype=np.uint8)
    det_mask[8:24, 8:24] = 1
    det_bounds = ((-8.40, 116.30), (-8.30, 116.40))
    ov_df, ov_msg = compute_detection_slope_overlay(det_mask, det_bounds, terrain_map)
    assert ov_df is not None
    assert "Lombok" in (ov_msg or "")
    assert pytest.approx(float(ov_df["Persentase (%)"].sum()), abs=0.2) == 100.0
