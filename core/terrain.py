"""Modul pra-pemrosesan DEM (DEMNAS), turunan terrain, kontur, profil elevasi, dan statistik zonal."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from affine import Affine
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import CRS, Geod
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.mask import mask as rasterio_mask
from rasterio.merge import merge as rasterio_merge
from rasterio.transform import from_bounds, rowcol, xy as transform_xy
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, Point, box
from skimage.measure import find_contours
import streamlit as st

from core.config import find_child_ci, get_dem_cache_dir, get_dem_dir

_GEOD_WGS84 = Geod(ellps="WGS84")

# Klasifikasi 5 kelas kemiringan lereng (derajat)
SLOPE_CLASSES: list[tuple[float, float, str, str, str]] = [
    (0.0, 8.0, "0-8°", "#D8EAD2", "Datar–Landai"),
    (8.0, 15.0, "8-15°", "#F9E79F", "Agak Curam"),
    (15.0, 25.0, "15-25°", "#F5B971", "Curam"),
    (25.0, 45.0, "25-45°", "#E07A5F", "Sangat Curam"),
    (45.0, float("inf"), ">45°", "#9B2226", "Terjal"),
]

# Klasifikasi zona kerawanan indikatif sederhana berbasis lereng saja
SUSCEPTIBILITY_CLASSES: list[tuple[float, float, str, str]] = [
    (0.0, 15.0, "Rendah (0-15°)", "#86EFAC"),
    (15.0, 25.0, "Sedang (15-25°)", "#FCD34D"),
    (25.0, float("inf"), "Tinggi (>25°)", "#F87171"),
]

# Colormap elevasi: hijau -> krem -> cokelat -> putih
_ELEV_CMAP = LinearSegmentedColormap.from_list(
    "dem_elev",
    ["#2E6F40", "#7FA979", "#E9E2C8", "#A67C52", "#6F4E37", "#FFFFFF"],
)


def _hex_to_rgba(hex_color: str, alpha: int = 230) -> tuple[int, int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        alpha,
    )


def _array_to_png_bytes(rgba: np.ndarray) -> bytes:
    """Simpan array RGBA uint8 (H, W, 4) menjadi PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _fill_nan_nearest(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isi piksel NaN sementara dengan tetangga valid terdekat agar gradien tepi tidak membentuk tebing semu."""
    valid = np.isfinite(arr)
    if not valid.any():
        return np.zeros_like(arr, dtype=np.float32), valid
    if valid.all():
        return arr.astype(np.float32), valid
    _, indices = distance_transform_edt(~valid, return_indices=True)
    filled = arr[tuple(indices)].astype(np.float32)
    return filled, valid


def determine_utm_crs(region_gdf: gpd.GeoDataFrame) -> CRS:
    """Tentukan CRS UTM metrik otomatis dari centroid poligon wilayah studi."""
    gdf_4326 = region_gdf.to_crs("EPSG:4326") if str(region_gdf.crs).upper() != "EPSG:4326" else region_gdf
    centroid = gdf_4326.geometry.union_all().centroid
    zone = int((centroid.x + 180.0) // 6.0) + 1
    epsg = (32600 if centroid.y >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def discover_dem_files_by_region(
    dem_dir: Path,
    study_gdf: gpd.GeoDataFrame,
) -> dict[str, list[Path]]:
    """Kelompokkan GeoTIFF DEM per wilayah (Lombok/Palu) berdasarkan irisan spasial bounds terhadap shapefile."""
    result: dict[str, list[Path]] = {"Lombok": [], "Palu": []}
    if not dem_dir.is_dir() or study_gdf is None or study_gdf.empty:
        return result

    region_polys: dict[str, Any] = {}
    for region in ("Lombok", "Palu"):
        sub = study_gdf[study_gdf["nama_wilayah"].astype(str).str.contains(region, case=False, na=False)]
        if not sub.empty:
            region_polys[region] = sub.geometry.union_all()

    tif_files = sorted(
        p for p in dem_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )

    for tif_path in tif_files:
        try:
            with rasterio.open(tif_path) as src:
                if src.crs is None:
                    continue
                west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
            file_box = box(west, south, east, north)
            for region, poly in region_polys.items():
                if file_box.intersects(poly):
                    result[region].append(tif_path)
        except Exception:
            continue

    return result


def _merge_and_clip_to_4326(
    tif_paths: list[Path],
    region_gdf: gpd.GeoDataFrame,
    max_display_px: int = 1500,
) -> tuple[np.ndarray, Affine, tuple[tuple[float, float], tuple[float, float]]]:
    """Gabungkan lembar DEM (rasterio.merge), clip ke poligon wilayah, lalu pastikan EPSG:4326 & ukuran ringan."""
    region_4326 = region_gdf.to_crs("EPSG:4326") if str(region_gdf.crs).upper() != "EPSG:4326" else region_gdf
    shapes = [geom.__geo_interface__ for geom in region_4326.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        raise ValueError("Geometri poligon wilayah studi kosong.")

    # Buka semua tile sebagai WarpedVRT dalam EPSG:4326 agar aman meski proyeksi/nodata antarsheet berbeda
    opened_srcs = []
    vrts = []
    try:
        for p in tif_paths:
            src = rasterio.open(p)
            opened_srcs.append(src)
            if src.crs is None:
                raise ValueError(f"Berkas DEM '{p.name}' tidak memiliki metadata CRS.")
            vrt = WarpedVRT(src, crs="EPSG:4326", resampling=Resampling.bilinear, dst_nodata=np.nan, dtype="float32")
            vrts.append(vrt)

        if len(vrts) == 1:
            merged_src = vrts[0]
            clipped, clipped_transform = rasterio_mask(merged_src, shapes, crop=True, filled=False, nodata=np.nan)
            elev = clipped[0].astype(np.float32)
            if np.ma.isMaskedArray(elev):
                elev = elev.filled(np.nan)
            src_transform = clipped_transform
        else:
            merged_arr, merged_transform = rasterio_merge(vrts, nodata=np.nan, dtype="float32")
            merged_h, merged_w = merged_arr.shape[1], merged_arr.shape[2]
            with MemoryFile() as memfile:
                with memfile.open(
                    driver="GTiff",
                    height=merged_h,
                    width=merged_w,
                    count=1,
                    dtype="float32",
                    crs="EPSG:4326",
                    transform=merged_transform,
                    nodata=np.nan,
                ) as tmp_ds:
                    tmp_ds.write(merged_arr[0], 1)
                    clipped, clipped_transform = rasterio_mask(tmp_ds, shapes, crop=True, filled=False, nodata=np.nan)
            elev = clipped[0].astype(np.float32)
            if np.ma.isMaskedArray(elev):
                elev = elev.filled(np.nan)
            src_transform = clipped_transform
    finally:
        for vrt in vrts:
            vrt.close()
        for src in opened_srcs:
            src.close()

    # Bersihkan nilai ekstrim/nodata tidak valid
    elev[~np.isfinite(elev)] = np.nan
    elev[elev < -500.0] = np.nan
    elev[elev > 9000.0] = np.nan

    if not np.isfinite(elev).any():
        raise ValueError("Tidak ada nilai elevasi valid di dalam poligon wilayah studi.")

    # Downsample ke maksimal max_display_px pada sisi terpanjang agar ringan di Streamlit Cloud
    h, w = elev.shape
    longest = max(h, w)
    if longest > max_display_px:
        scale = max_display_px / float(longest)
        dst_h = max(1, int(round(h * scale)))
        dst_w = max(1, int(round(w * scale)))
        west, south, east, north = rasterio.transform.array_bounds(h, w, src_transform)
        dst_transform = from_bounds(west, south, east, north, dst_w, dst_h)
        dst_arr = np.full((dst_h, dst_w), -9999.0, dtype=np.float32)
        src_filled = np.where(np.isfinite(elev), elev, -9999.0).astype(np.float32)
        reproject(
            source=src_filled,
            destination=dst_arr,
            src_transform=src_transform,
            src_crs="EPSG:4326",
            src_nodata=-9999.0,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )
        dst_arr[dst_arr == -9999.0] = np.nan
        elev = dst_arr
        src_transform = dst_transform

    h_out, w_out = elev.shape
    west, south, east, north = rasterio.transform.array_bounds(h_out, w_out, src_transform)
    bounds_wgs84 = ((float(south), float(west)), (float(north), float(east)))
    return elev, src_transform, bounds_wgs84


def _compute_utm_derivatives(
    elev_4326: np.ndarray,
    transform_4326: Affine,
    utm_crs: CRS,
    max_px: int = 1500,
) -> dict[str, Any]:
    """Reproject DEM ke CRS metrik UTM, hitung slope/aspect/hillshade & statistik zonal."""
    h, w = elev_4326.shape
    bounds_4326 = rasterio.transform.array_bounds(h, w, transform_4326)
    utm_transform, utm_w, utm_h = calculate_default_transform(
        "EPSG:4326", utm_crs, w, h, *bounds_4326
    )

    if max(utm_w, utm_h) > max_px:
        scale = max_px / float(max(utm_w, utm_h))
        utm_w = max(1, int(round(utm_w * scale)))
        utm_h = max(1, int(round(utm_h * scale)))
        # Hitung ulang transform pada bounding box UTM yang sama
        west_u, south_u, east_u, north_u = transform_bounds("EPSG:4326", utm_crs, *bounds_4326, densify_pts=21)
        utm_transform = from_bounds(west_u, south_u, east_u, north_u, utm_w, utm_h)

    elev_utm = np.full((utm_h, utm_w), -9999.0, dtype=np.float32)
    src_filled = np.where(np.isfinite(elev_4326), elev_4326, -9999.0).astype(np.float32)
    reproject(
        source=src_filled,
        destination=elev_utm,
        src_transform=transform_4326,
        src_crs="EPSG:4326",
        src_nodata=-9999.0,
        dst_transform=utm_transform,
        dst_crs=utm_crs,
        dst_nodata=-9999.0,
        resampling=Resampling.bilinear,
    )
    elev_utm[elev_utm == -9999.0] = np.nan

    filled_utm, valid_utm = _fill_nan_nearest(elev_utm)
    pixel_x = abs(float(utm_transform.a))
    pixel_y = abs(float(utm_transform.e))

    dz_dy, dz_dx = np.gradient(filled_utm, pixel_y, pixel_x)
    slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    aspect_deg = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0
    aspect_deg = aspect_deg.astype(np.float32)
    flat = (np.abs(dz_dx) + np.abs(dz_dy)) < 1e-8
    aspect_deg[flat] = np.nan

    # Hillshade standar (azimuth 315°, altitude 45°)
    az_rad = np.radians(315.0)
    alt_rad = np.radians(45.0)
    aspect_rad = np.radians(np.where(np.isfinite(aspect_deg), aspect_deg, 0.0))
    hs = (
        np.sin(alt_rad) * np.cos(slope_rad)
        + np.cos(alt_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad)
    )
    hillshade = (np.clip(hs, 0.0, 1.0) * 255.0).astype(np.float32)

    slope_deg[~valid_utm] = np.nan
    aspect_deg[~valid_utm] = np.nan
    hillshade[~valid_utm] = np.nan

    # Statistik zonal di CRS metrik (km2)
    pixel_area_km2 = (pixel_x * pixel_y) / 1_000_000.0
    valid_elev = elev_utm[valid_utm]
    valid_slope = slope_deg[valid_utm]
    valid_count = int(valid_utm.sum())
    total_area_km2 = float(valid_count * pixel_area_km2)

    class_stats: list[dict[str, Any]] = []
    for low_v, high_v, cls_label, cls_color, cls_desc in SLOPE_CLASSES:
        if np.isinf(high_v):
            cnt = int((valid_slope >= low_v).sum())
        else:
            cnt = int(((valid_slope >= low_v) & (valid_slope < high_v)).sum())
        pct = (100.0 * cnt / valid_count) if valid_count > 0 else 0.0
        area_km2 = cnt * pixel_area_km2
        class_stats.append(
            {
                "kelas": cls_label,
                "keterangan": cls_desc,
                "warna": cls_color,
                "persen": float(pct),
                "luas_km2": float(area_km2),
            }
        )

    zonal_stats = {
        "utm_crs": str(utm_crs),
        "resolusi_m": float((pixel_x + pixel_y) / 2.0),
        "luas_total_km2": total_area_km2,
        "elev_min_m": float(np.nanmin(valid_elev)) if valid_elev.size else 0.0,
        "elev_mean_m": float(np.nanmean(valid_elev)) if valid_elev.size else 0.0,
        "elev_max_m": float(np.nanmax(valid_elev)) if valid_elev.size else 0.0,
        "slope_mean_deg": float(np.nanmean(valid_slope)) if valid_slope.size else 0.0,
        "slope_max_deg": float(np.nanmax(valid_slope)) if valid_slope.size else 0.0,
        "kelas_lereng": class_stats,
    }

    # Reproject turunan kembali ke grid EPSG:4326 untuk tampilan & inspeksi konsisten
    def _to_4326(arr_utm: np.ndarray, resampling: Resampling) -> np.ndarray:
        out_arr = np.full((h, w), -9999.0, dtype=np.float32)
        src_arr = np.where(np.isfinite(arr_utm), arr_utm, -9999.0).astype(np.float32)
        reproject(
            source=src_arr,
            destination=out_arr,
            src_transform=utm_transform,
            src_crs=utm_crs,
            src_nodata=-9999.0,
            dst_transform=transform_4326,
            dst_crs="EPSG:4326",
            dst_nodata=-9999.0,
            resampling=resampling,
        )
        out_arr[out_arr == -9999.0] = np.nan
        return out_arr

    slope_4326 = _to_4326(slope_deg, Resampling.bilinear)
    aspect_4326 = _to_4326(aspect_deg, Resampling.nearest)
    hillshade_4326 = _to_4326(hillshade, Resampling.bilinear)

    # Sinkronkan mask valid terhadap elev_4326
    valid_4326 = np.isfinite(elev_4326)
    slope_4326[~valid_4326] = np.nan
    aspect_4326[~valid_4326] = np.nan
    hillshade_4326[~valid_4326] = np.nan

    return {
        "slope_4326": slope_4326,
        "aspect_4326": aspect_4326,
        "hillshade_4326": hillshade_4326,
        "zonal_stats": zonal_stats,
    }


def render_terrain_pngs(
    elev_4326: np.ndarray,
    hillshade_4326: np.ndarray,
    slope_4326: np.ndarray,
    elev_min: float,
    elev_max: float,
) -> dict[str, bytes]:
    """Render raster elevasi, hillshade, kelas lereng, dan zona kerawanan sederhana menjadi RGBA PNG."""
    h, w = elev_4326.shape
    valid = np.isfinite(elev_4326)

    # 1. Elevasi (hijau-krem-cokelat-putih)
    span = max(elev_max - elev_min, 1e-3)
    norm_e = np.clip((np.where(valid, elev_4326, elev_min) - elev_min) / span, 0.0, 1.0)
    rgba_e = (_ELEV_CMAP(norm_e) * 255.0).astype(np.uint8)
    rgba_e[..., 3] = np.where(valid, 230, 0).astype(np.uint8)

    # 2. Hillshade (skala abu-abu relief bayangan)
    hs_valid = valid & np.isfinite(hillshade_4326)
    hs_u8 = np.clip(np.where(hs_valid, hillshade_4326, 0.0), 0, 255).astype(np.uint8)
    rgba_hs = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_hs[..., 0] = hs_u8
    rgba_hs[..., 1] = hs_u8
    rgba_hs[..., 2] = hs_u8
    rgba_hs[..., 3] = np.where(hs_valid, 235, 0).astype(np.uint8)

    # 3. Kemiringan lereng (5 kelas berurutan lembut)
    rgba_sl = np.zeros((h, w, 4), dtype=np.uint8)
    sl_valid = valid & np.isfinite(slope_4326)
    for low_v, high_v, _, cls_hex, _ in SLOPE_CLASSES:
        cond = sl_valid & (slope_4326 >= low_v) if np.isinf(high_v) else sl_valid & (slope_4326 >= low_v) & (slope_4326 < high_v)
        rgba_sl[cond] = _hex_to_rgba(cls_hex, alpha=225)

    # 4. Zona kerawanan indikatif berbasis lereng (rendah/sedang/tinggi)
    rgba_sus = np.zeros((h, w, 4), dtype=np.uint8)
    for low_v, high_v, _, sus_hex in SUSCEPTIBILITY_CLASSES:
        cond = sl_valid & (slope_4326 >= low_v) if np.isinf(high_v) else sl_valid & (slope_4326 >= low_v) & (slope_4326 < high_v)
        rgba_sus[cond] = _hex_to_rgba(sus_hex, alpha=215)

    return {
        "elevation_png": _array_to_png_bytes(rgba_e),
        "hillshade_png": _array_to_png_bytes(rgba_hs),
        "slope_png": _array_to_png_bytes(rgba_sl),
        "susceptibility_png": _array_to_png_bytes(rgba_sus),
    }


def extract_contours_geojson(
    elev_4326: np.ndarray,
    transform_4326: Affine,
    interval: float = 100.0,
    max_grid_px: int = 500,
) -> dict[str, Any]:
    """Ekstrak garis kontur elevasi ringan menjadi GeoJSON dengan properti ketinggian."""
    h, w = elev_4326.shape
    stride = max(1, int(np.ceil(max(h, w) / float(max_grid_px))))
    sub_elev = elev_4326[::stride, ::stride]
    sub_transform = transform_4326 @ Affine.scale(stride, stride)

    valid = np.isfinite(sub_elev)
    if not valid.any():
        return {"type": "FeatureCollection", "features": []}

    vmin = float(np.nanmin(sub_elev))
    vmax = float(np.nanmax(sub_elev))
    step = max(float(interval), 10.0)
    first_lvl = np.ceil(vmin / step) * step
    levels = np.arange(first_lvl, vmax, step)
    if levels.size == 0:
        return {"type": "FeatureCollection", "features": []}

    # Isi NaN sementara dengan nilai sangat rendah di luar rentang agar kontur tidak menyilang area kosong semu
    arr_for_contour = np.where(valid, sub_elev, vmin - step * 10.0)
    features: list[dict[str, Any]] = []

    for lvl in levels[:40]:
        raw_lines = find_contours(arr_for_contour, level=float(lvl))
        for line in raw_lines:
            if len(line) < 5:
                continue
            rows = line[:, 0]
            cols = line[:, 1]
            # Buang segmen yang menyentuh batas nodata
            r_idx = np.clip(np.round(rows).astype(int), 0, sub_elev.shape[0] - 1)
            c_idx = np.clip(np.round(cols).astype(int), 0, sub_elev.shape[1] - 1)
            valid_frac = float(valid[r_idx, c_idx].mean())
            if valid_frac < 0.85:
                continue

            xs, ys = transform_xy(sub_transform, rows, cols, offset="center")
            ls = LineString(zip(xs, ys)).simplify(0.0003, preserve_topology=False)
            if ls.is_empty or ls.length < 0.002:
                continue

            features.append(
                {
                    "type": "Feature",
                    "properties": {"elevation": float(round(float(lvl), 1))},
                    "geometry": ls.__geo_interface__,
                }
            )

    return {"type": "FeatureCollection", "features": features}


def process_region_dem(
    region_name: str,
    tif_paths: list[Path],
    region_gdf: gpd.GeoDataFrame,
    max_display_px: int = 1500,
) -> dict[str, Any]:
    """Proses penuh DEM untuk satu wilayah: merge, clip, UTM derivatif, PNG overlay, dan statistik."""
    elev_4326, transform_4326, bounds_wgs84 = _merge_and_clip_to_4326(
        tif_paths, region_gdf, max_display_px=max_display_px
    )
    utm_crs = determine_utm_crs(region_gdf)
    deriv = _compute_utm_derivatives(elev_4326, transform_4326, utm_crs=utm_crs, max_px=max_display_px)
    zonal = deriv["zonal_stats"]

    pngs = render_terrain_pngs(
        elev_4326=elev_4326,
        hillshade_4326=deriv["hillshade_4326"],
        slope_4326=deriv["slope_4326"],
        elev_min=zonal["elev_min_m"],
        elev_max=zonal["elev_max_m"],
    )

    return {
        "region": region_name,
        "bounds_wgs84": bounds_wgs84,
        "transform": transform_4326,
        "shape": elev_4326.shape,
        "elev_4326": elev_4326,
        "slope_4326": deriv["slope_4326"],
        "aspect_4326": deriv["aspect_4326"],
        "hillshade_4326": deriv["hillshade_4326"],
        "zonal_stats": zonal,
        "source_files": [p.name for p in tif_paths],
        **pngs,
    }


def save_region_cache(region_data: dict[str, Any], cache_root: Path) -> Path:
    """Simpan raster turunan ringan (PNG, metadata JSON, grid NPZ terkompresi) untuk deployment cloud."""
    region_name = str(region_data["region"])
    out_dir = cache_root / region_name
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "elevation.png").write_bytes(region_data["elevation_png"])
    (out_dir / "hillshade.png").write_bytes(region_data["hillshade_png"])
    (out_dir / "slope_class.png").write_bytes(region_data["slope_png"])
    (out_dir / "susceptibility.png").write_bytes(region_data["susceptibility_png"])

    np.savez_compressed(
        out_dir / "terrain_grid.npz",
        elev_4326=region_data["elev_4326"].astype(np.float32),
        slope_4326=region_data["slope_4326"].astype(np.float32),
        aspect_4326=region_data["aspect_4326"].astype(np.float32),
        hillshade_4326=region_data["hillshade_4326"].astype(np.float32),
    )

    t: Affine = region_data["transform"]
    meta = {
        "region": region_name,
        "bounds_wgs84": region_data["bounds_wgs84"],
        "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
        "shape": list(region_data["shape"]),
        "zonal_stats": region_data["zonal_stats"],
        "source_files": region_data.get("source_files", []),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_region_cache(region_dir: Path) -> dict[str, Any] | None:
    """Muat cache DEM turunan ringan dari disk."""
    meta_path = find_child_ci(region_dir, "metadata.json")
    npz_path = find_child_ci(region_dir, "terrain_grid.npz")
    if meta_path is None or npz_path is None:
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    t_vals = meta["transform"]
    transform_4326 = Affine(*t_vals[:6])
    bounds_raw = meta["bounds_wgs84"]
    bounds_wgs84 = (
        (float(bounds_raw[0][0]), float(bounds_raw[0][1])),
        (float(bounds_raw[1][0]), float(bounds_raw[1][1])),
    )

    with np.load(npz_path) as npz:
        elev_4326 = npz["elev_4326"].astype(np.float32)
        slope_4326 = npz["slope_4326"].astype(np.float32)
        aspect_4326 = npz["aspect_4326"].astype(np.float32)
        hillshade_4326 = npz["hillshade_4326"].astype(np.float32)

    elev_png = (find_child_ci(region_dir, "elevation.png") or Path()).read_bytes() if find_child_ci(region_dir, "elevation.png") else None
    hs_png = (find_child_ci(region_dir, "hillshade.png") or Path()).read_bytes() if find_child_ci(region_dir, "hillshade.png") else None
    sl_png = (find_child_ci(region_dir, "slope_class.png") or Path()).read_bytes() if find_child_ci(region_dir, "slope_class.png") else None
    sus_png = (find_child_ci(region_dir, "susceptibility.png") or Path()).read_bytes() if find_child_ci(region_dir, "susceptibility.png") else None

    if not all([elev_png, hs_png, sl_png, sus_png]):
        zonal = meta["zonal_stats"]
        pngs = render_terrain_pngs(
            elev_4326, hillshade_4326, slope_4326, zonal["elev_min_m"], zonal["elev_max_m"]
        )
    else:
        pngs = {
            "elevation_png": elev_png,
            "hillshade_png": hs_png,
            "slope_png": sl_png,
            "susceptibility_png": sus_png,
        }

    return {
        "region": meta["region"],
        "bounds_wgs84": bounds_wgs84,
        "transform": transform_4326,
        "shape": tuple(elev_4326.shape),
        "elev_4326": elev_4326,
        "slope_4326": slope_4326,
        "aspect_4326": aspect_4326,
        "hillshade_4326": hillshade_4326,
        "zonal_stats": meta["zonal_stats"],
        "source_files": meta.get("source_files", []),
        **pngs,
    }


@st.cache_data(show_spinner=False)
def load_all_terrain_data(
    dem_dir_str: str | None = None,
    cache_dir_str: str | None = None,
    _study_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None, str | None]:
    """Muat data terrain seluruh wilayah yang tersedia (prioritas cache ringan / GeoTIFF DEMNAS)."""
    # Jika folder DEMNAS mentah ada dan cache lokal belum dibuat, proses langsung dari GeoTIFF
    dem_dir = Path(dem_dir_str) if dem_dir_str else get_dem_dir()
    cache_dir = Path(cache_dir_str) if cache_dir_str else get_dem_cache_dir()

    if cache_dir is not None and cache_dir.is_dir():
        loaded: dict[str, dict[str, Any]] = {}
        for region in ("Lombok", "Palu"):
            sub = find_child_ci(cache_dir, region)
            if sub is not None and sub.is_dir():
                data = load_region_cache(sub)
                if data is not None:
                    loaded[region] = data
        if loaded:
            return loaded, f"cache ringan ({cache_dir.name})", None

    if dem_dir is not None and dem_dir.is_dir() and _study_gdf is not None and not _study_gdf.empty:
        mapping = discover_dem_files_by_region(dem_dir, _study_gdf)
        loaded = {}
        errors: list[str] = []
        for region, paths in mapping.items():
            if not paths:
                continue
            sub_gdf = _study_gdf[_study_gdf["nama_wilayah"].astype(str).str.contains(region, case=False, na=False)]
            try:
                loaded[region] = process_region_dem(region, paths, sub_gdf)
            except Exception as exc:
                errors.append(f"{region}: {exc}")
        if loaded:
            warn_txt = "; ".join(errors) if errors else None
            return loaded, f"GeoTIFF DEM ({dem_dir.name})", warn_txt
        if errors:
            return {}, None, "; ".join(errors)

    return {}, None, None


def aspect_to_compass(deg: float | None) -> str:
    """Konversi sudut aspect (0..360°) menjadi arah mata angin Bahasa Indonesia."""
    if deg is None or not np.isfinite(deg):
        return "Datar"
    dirs = [
        "Utara",
        "Timur Laut",
        "Timur",
        "Tenggara",
        "Selatan",
        "Barat Daya",
        "Barat",
        "Barat Laut",
    ]
    idx = int((float(deg) + 22.5) // 45.0) % 8
    return dirs[idx]


def classify_slope_value(slope_deg: float) -> tuple[str, str]:
    """Kembalikan (label kelas lereng, zona kerawanan indikatif) untuk sudut kemiringan."""
    cls_label = SLOPE_CLASSES[-1][2]
    for low_v, high_v, label, _, desc in SLOPE_CLASSES:
        if np.isinf(high_v) or slope_deg < high_v:
            if slope_deg >= low_v:
                cls_label = f"{label} ({desc})"
                break

    sus_label = SUSCEPTIBILITY_CLASSES[-1][2]
    for low_v, high_v, s_label, _ in SUSCEPTIBILITY_CLASSES:
        if np.isinf(high_v) or slope_deg < high_v:
            if slope_deg >= low_v:
                sus_label = s_label
                break

    return cls_label, sus_label


def sample_terrain_at_point(
    lat: float,
    lon: float,
    terrain_map: dict[str, dict[str, Any]],
    study_gdf: gpd.GeoDataFrame | None = None,
) -> dict[str, Any]:
    """Ambil nilai elevasi, kemiringan, aspect, dan kelas lereng pada titik (lat, lon)."""
    pt = Point(float(lon), float(lat))

    # Validasi apakah titik di dalam poligon wilayah studi (bila shapefile tersedia)
    in_study_poly = True
    matched_region = None
    if study_gdf is not None and not study_gdf.empty:
        in_study_poly = False
        for _, row in study_gdf.iterrows():
            geom = row["geometry"]
            if geom is not None and geom.covers(pt):
                in_study_poly = True
                nm = str(row.get("nama_wilayah", ""))
                if "lombok" in nm.lower():
                    matched_region = "Lombok"
                elif "palu" in nm.lower():
                    matched_region = "Palu"
                break

    # Cari region terrain yang mencakup titik
    search_order = ([matched_region] if matched_region in terrain_map else []) + [
        r for r in terrain_map if r != matched_region
    ]

    for reg in search_order:
        tdata = terrain_map[reg]
        (south, west), (north, east) = tdata["bounds_wgs84"]
        if not (south <= lat <= north and west <= lon <= east):
            continue

        h, w = tdata["elev_4326"].shape
        r, c = rowcol(tdata["transform"], float(lon), float(lat))
        if not (0 <= r < h and 0 <= c < w):
            continue

        elev_val = float(tdata["elev_4326"][r, c])
        if not np.isfinite(elev_val):
            continue

        slope_val = float(tdata["slope_4326"][r, c])
        aspect_val = float(tdata["aspect_4326"][r, c])
        slope_ok = slope_val if np.isfinite(slope_val) else 0.0
        cls_label, sus_label = classify_slope_value(slope_ok)

        return {
            "valid": True,
            "region": reg,
            "lat": float(lat),
            "lon": float(lon),
            "elev_m": elev_val,
            "slope_deg": slope_ok,
            "aspect_deg": aspect_val if np.isfinite(aspect_val) else None,
            "compass": aspect_to_compass(aspect_val if np.isfinite(aspect_val) else None),
            "slope_class": cls_label,
            "susceptibility": sus_label,
            "message": None,
        }

    if not in_study_poly:
        msg = "Titik yang dipilih berada di luar batas poligon wilayah studi maupun cakupan DEM."
    else:
        msg = "Titik berada di luar cakupan data DEM atau bernilai NoData."

    return {
        "valid": False,
        "lat": float(lat),
        "lon": float(lon),
        "message": msg,
    }


def compute_elevation_profile(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    terrain_map: dict[str, dict[str, Any]],
    num_samples: int = 120,
) -> dict[str, Any]:
    """Hitung profil elevasi sepanjang garis geodesik antara Titik A dan Titik B (jarak dalam meter)."""
    _, _, total_dist_m = _GEOD_WGS84.inv(lon1, lat1, lon2, lat2)
    if total_dist_m < 1.0:
        return {"valid": False, "message": "Titik awal dan akhir terlalu berdekatan untuk membuat profil elevasi."}

    mid_pts = _GEOD_WGS84.npts(lon1, lat1, lon2, lat2, max(2, num_samples - 2))
    coords = [(lon1, lat1)] + list(mid_pts) + [(lon2, lat2)]

    distances = np.linspace(0.0, float(total_dist_m), len(coords))
    elevations: list[float] = []
    slopes: list[float] = []
    valid_count = 0

    for lon_i, lat_i in coords:
        sample = sample_terrain_at_point(lat_i, lon_i, terrain_map, study_gdf=None)
        if sample["valid"]:
            elevations.append(sample["elev_m"])
            slopes.append(sample["slope_deg"])
            valid_count += 1
        else:
            elevations.append(np.nan)
            slopes.append(np.nan)

    if valid_count < 2:
        return {
            "valid": False,
            "message": "Garis profil berada di luar cakupan DEM yang tersedia. Klik dua titik di dalam area DEM.",
        }

    return {
        "valid": True,
        "distances_m": distances,
        "elevations_m": np.asarray(elevations, dtype=np.float32),
        "slopes_deg": np.asarray(slopes, dtype=np.float32),
        "total_dist_m": float(total_dist_m),
        "valid_points": valid_count,
        "message": None,
    }


def compute_detection_slope_overlay(
    mask: np.ndarray,
    bounds_wgs84: tuple[tuple[float, float], tuple[float, float]],
    terrain_map: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame | None, str | None]:
    """Hitung distribusi kelas lereng di area longsor terdeteksi (khusus citra bergeoreferensi)."""
    (det_south, det_west), (det_north, det_east) = bounds_wgs84
    det_box = box(det_west, det_south, det_east, det_north)
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if not mask_u8.any():
        return None, "Tidak ada piksel longsor terdeteksi pada citra ini untuk di-overlay ke kelas lereng."

    det_h, det_w = mask_u8.shape
    det_transform = from_bounds(det_west, det_south, det_east, det_north, det_w, det_h)

    # Cari DEM yang tumpang-tindih dengan bounds citra bergeoreferensi
    total_counts = {cls_label: 0 for _, _, cls_label, _, _ in SLOPE_CLASSES}
    overlap_found = False
    matched_regions: list[str] = []

    for reg, tdata in terrain_map.items():
        (dem_s, dem_w), (dem_n, dem_e) = tdata["bounds_wgs84"]
        dem_box = box(dem_w, dem_s, dem_e, dem_n)
        if not det_box.intersects(dem_box):
            continue

        dem_h, dem_w_px = tdata["slope_4326"].shape
        reproj_mask = np.zeros((dem_h, dem_w_px), dtype=np.uint8)
        reproject(
            source=mask_u8,
            destination=reproj_mask,
            src_transform=det_transform,
            src_crs="EPSG:4326",
            dst_transform=tdata["transform"],
            dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
        )
        hit = (reproj_mask > 0) & np.isfinite(tdata["slope_4326"])
        if not hit.any():
            continue

        overlap_found = True
        matched_regions.append(reg)
        hit_slopes = tdata["slope_4326"][hit]
        for low_v, high_v, cls_label, _, _ in SLOPE_CLASSES:
            if np.isinf(high_v):
                total_counts[cls_label] += int((hit_slopes >= low_v).sum())
            else:
                total_counts[cls_label] += int(((hit_slopes >= low_v) & (hit_slopes < high_v)).sum())

    if not overlap_found:
        return None, "Area citra bergeoreferensi ini tidak bertumpang-tindih dengan cakupan DEM yang tersedia."

    grand_total = sum(total_counts.values())
    if grand_total == 0:
        return None, "Tidak ada piksel longsor di area DEM yang valid."

    rows = []
    for _, _, cls_label, cls_color, cls_desc in SLOPE_CLASSES:
        cnt = total_counts[cls_label]
        rows.append(
            {
                "Kelas Lereng": f"{cls_label} ({cls_desc})",
                "Piksel Terdampak": cnt,
                "Persentase (%)": round(100.0 * cnt / grand_total, 2),
                "Warna": cls_color,
            }
        )

    info_msg = f"Wilayah DEM bertumpang-tindih: {', '.join(matched_regions)} ({grand_total:,} piksel sampel)."
    return pd.DataFrame(rows), info_msg


def export_terrain_geotiff_bytes(arr_4326: np.ndarray, transform_4326: Affine) -> bytes:
    """Ekspor raster turunan (slope atau hillshade) sebagai GeoTIFF EPSG:4326 di memori."""
    h, w = arr_4326.shape
    out = np.where(np.isfinite(arr_4326), arr_4326, -9999.0).astype(np.float32)
    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform_4326,
            nodata=-9999.0,
            compress="lzw",
        ) as dst:
            dst.write(out, 1)
        return memfile.read()
