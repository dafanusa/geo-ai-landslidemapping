"""Utilitas geospasial: shapefile, validasi Shapely, CSV koordinat manual, bounds GeoTIFF, dan peta Folium."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

import folium
from folium.plugins import MarkerCluster, MiniMap
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry import Point
import streamlit as st

from core.config import PALETTE, get_shapefile_dir
from core.inference import create_overlay_rgba

_GEOD_WGS84 = Geod(ellps="WGS84")

DUPLICATE_LOCATION_WARNING = "lokasi sama untuk beberapa file, posisi tidak informatif"
CENTROID_SOURCE_LABEL = "perkiraan: pusat wilayah"


def _friendly_area_name(stem: str) -> str:
    """Rapikan nama wilayah studi dari nama file shapefile (mis. Lombokt -> Lombok)."""
    low = stem.strip().lower()
    if "lombok" in low:
        return "Wilayah Studi Lombok"
    if "palu" in low:
        return "Wilayah Studi Palu"
    return stem.replace("_", " ").strip().title()


def infer_region_from_filename(filename: str) -> str | None:
    """Deteksi awalan nama wilayah ('Palu' atau 'Lombok', case-insensitive) dari nama berkas."""
    name_low = Path(str(filename)).name.strip().lower()
    if name_low.startswith("palu"):
        return "Palu"
    if name_low.startswith("lombok"):
        return "Lombok"
    return None


@st.cache_data(show_spinner=False)
def load_study_areas_gdf(shp_dir_str: str | None = None) -> tuple[gpd.GeoDataFrame | None, str | None]:
    """Muat semua shapefile wilayah studi, reproject ke EPSG:4326, dan sederhanakan geometri."""
    shp_dir = Path(shp_dir_str) if shp_dir_str else get_shapefile_dir()
    if shp_dir is None or not shp_dir.is_dir():
        return None, "Folder shapefile wilayah studi ('study areas shp') tidak ditemukan."

    shp_files = sorted(p for p in shp_dir.iterdir() if p.is_file() and p.suffix.lower() == ".shp")
    if not shp_files:
        return None, f"Tidak ada berkas .shp di '{shp_dir.name}'."

    frames: list[gpd.GeoDataFrame] = []
    errors: list[str] = []

    for shp_path in shp_files:
        try:
            gdf = gpd.read_file(shp_path)
            if gdf.empty:
                continue

            # Gunakan CRS dari .prj; jika kosong, asumsikan WGS84 bila rentang koordinat cocok
            if gdf.crs is None:
                minx, miny, maxx, maxy = gdf.total_bounds
                if -180 <= minx <= 180 and -90 <= miny <= 90 and -180 <= maxx <= 180 and -90 <= maxy <= 90:
                    gdf = gdf.set_crs("EPSG:4326")
                else:
                    errors.append(f"{shp_path.name}: tidak memiliki file .prj / CRS.")
                    continue
            elif str(gdf.crs).upper() != "EPSG:4326":
                gdf = gdf.to_crs("EPSG:4326")

            # Sederhanakan tipis agar tetap ringan namun akurat untuk validasi batas
            gdf = gdf.copy()
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.0002, preserve_topology=True)
            gdf["nama_wilayah"] = _friendly_area_name(shp_path.stem)
            gdf["sumber_shp"] = shp_path.name
            frames.append(gdf[["nama_wilayah", "sumber_shp", "geometry"]])
        except Exception as exc:
            errors.append(f"{shp_path.name}: {exc}")

    if not frames:
        msg = "Gagal memuat shapefile wilayah studi." + (f" ({'; '.join(errors)})" if errors else "")
        return None, msg

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    warning_msg = "; ".join(errors) if errors else None
    return combined, warning_msg


def get_region_geometries_and_centroids(
    study_gdf: gpd.GeoDataFrame | None,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    """Ekstrak poligon union dan titik tengah (centroid lat, lon) untuk Lombok dan Palu."""
    geoms: dict[str, Any] = {}
    centroids: dict[str, tuple[float, float]] = {}

    if study_gdf is None or study_gdf.empty:
        return geoms, centroids

    for region in ("Lombok", "Palu"):
        subset = study_gdf[study_gdf["nama_wilayah"].astype(str).str.contains(region, case=False, na=False)]
        if subset.empty:
            continue
        union_geom = subset.geometry.union_all()
        if union_geom is None or union_geom.is_empty:
            continue
        geoms[region] = union_geom
        c = union_geom.centroid
        centroids[region] = (float(c.y), float(c.x))

    return geoms, centroids


def validate_point_in_region(
    filename: str,
    lat: float,
    lon: float,
    region_geoms: dict[str, Any],
) -> str | None:
    """Validasi apakah titik (lat, lon) berada di dalam poligon wilayah yang sesuai nama berkas."""
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return "Koordinat di luar rentang valid (-90..90, -180..180)."

    expected_region = infer_region_from_filename(filename)
    if expected_region is None or expected_region not in region_geoms:
        return None

    pt = Point(float(lon), float(lat))
    expected_geom = region_geoms[expected_region]
    if expected_geom.covers(pt):
        return None

    # Cek apakah titik justru masuk ke wilayah lain pada shapefile
    other_hits = [
        reg
        for reg, geom in region_geoms.items()
        if reg != expected_region and geom is not None and geom.covers(pt)
    ]
    if other_hits:
        return f"Peringatan: titik di luar poligon {expected_region} (berada di wilayah {', '.join(other_hits)})"
    return f"Peringatan: titik berada di luar poligon wilayah {expected_region}"


def build_initial_batch_coord_df(
    non_geo_items: list[dict[str, Any]],
    study_gdf: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Buat tabel koordinat awal yang kosong (NaN) tanpa menebak lokasi dari nama berkas."""
    rows: list[dict[str, Any]] = []
    for item in non_geo_items:
        rows.append(
            {
                "Nama File": str(item["filename"]),
                "Latitude": np.nan,
                "Longitude": np.nan,
                "Sumber": "",
                "Status": "Tanpa koordinat (tidak ditampilkan di peta)",
            }
        )
    return pd.DataFrame(rows)


def sync_coord_edits(prev_df: pd.DataFrame, edited_df: pd.DataFrame) -> pd.DataFrame:
    """Perbarui kolom Sumber otomatis saat pengguna mengedit atau mengosongkan Latitude/Longitude."""
    out = edited_df.copy()
    for idx in range(len(out)):
        lat_new = pd.to_numeric(out.at[idx, "Latitude"], errors="coerce")
        lon_new = pd.to_numeric(out.at[idx, "Longitude"], errors="coerce")

        if pd.isna(lat_new) and pd.isna(lon_new):
            out.at[idx, "Sumber"] = ""
            continue

        if idx < len(prev_df):
            lat_old = pd.to_numeric(prev_df.at[idx, "Latitude"], errors="coerce")
            lon_old = pd.to_numeric(prev_df.at[idx, "Longitude"], errors="coerce")
            lat_changed = (pd.isna(lat_old) != pd.isna(lat_new)) or (
                pd.notna(lat_old) and pd.notna(lat_new) and abs(float(lat_old) - float(lat_new)) > 1e-9
            )
            lon_changed = (pd.isna(lon_old) != pd.isna(lon_new)) or (
                pd.notna(lon_old) and pd.notna(lon_new) and abs(float(lon_old) - float(lon_new)) > 1e-9
            )
            if lat_changed or lon_changed:
                out.at[idx, "Sumber"] = "manual"
        else:
            out.at[idx, "Sumber"] = "manual"

    return out


def generate_coord_csv_template(filenames: list[str]) -> bytes:
    """Hasilkan template CSV koordinat dengan kolom nama_file, lat, lon."""
    rows = [{"nama_file": fn, "lat": "", "lon": ""} for fn in filenames]
    if not rows:
        rows = [
            {"nama_file": "Palu0001.tif", "lat": "", "lon": ""},
            {"nama_file": "Lombok003.tif", "lat": "", "lon": ""},
        ]
    buf = io.StringIO()
    pd.DataFrame(rows, columns=["nama_file", "lat", "lon"]).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


def parse_coord_csv(csv_bytes: bytes) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """Parse file CSV koordinat (nama_file, lat, lon) dan kembalikan pemetaan + daftar peringatan."""
    if not csv_bytes:
        raise ValueError("Berkas CSV kosong.")

    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as exc:
        raise ValueError(f"Gagal membaca CSV koordinat: {exc}") from exc

    if df.empty:
        raise ValueError("Berkas CSV tidak berisi baris data.")

    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    name_col = col_map.get("nama_file") or col_map.get("filename") or col_map.get("file")
    lat_col = col_map.get("lat") or col_map.get("latitude")
    lon_col = col_map.get("lon") or col_map.get("lng") or col_map.get("longitude")

    if not name_col or not lat_col or not lon_col:
        raise ValueError("Format CSV harus memiliki kolom 'nama_file', 'lat', dan 'lon'.")

    mapping: dict[str, tuple[float, float]] = {}
    warnings: list[str] = []

    for row_num, row in df.iterrows():
        raw_name = str(row[name_col]).strip()
        if not raw_name or raw_name.lower() == "nan":
            continue

        lat_val = pd.to_numeric(row[lat_col], errors="coerce")
        lon_val = pd.to_numeric(row[lon_col], errors="coerce")

        # Baris kosong sengaja dilewati
        if pd.isna(lat_val) and pd.isna(lon_val):
            continue

        if pd.isna(lat_val) or pd.isna(lon_val):
            warnings.append(f"Baris {row_num + 2} ({raw_name}): lat atau lon tidak valid/kosong.")
            continue

        lat_f, lon_f = float(lat_val), float(lon_val)
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            warnings.append(f"Baris {row_num + 2} ({raw_name}): koordinat di luar batas (-90..90, -180..180).")
            continue

        name_key = Path(raw_name).name.lower()
        stem_key = Path(raw_name).stem.lower()
        mapping[name_key] = (lat_f, lon_f)
        mapping.setdefault(stem_key, (lat_f, lon_f))

    return mapping, warnings


def apply_coord_csv_to_df(
    coord_df: pd.DataFrame,
    csv_mapping: dict[str, tuple[float, float]],
) -> tuple[pd.DataFrame, int]:
    """Terapkan koordinat dari CSV ke tabel koordinat manual dengan label 'posisi perkiraan'."""
    out = coord_df.copy()
    updated = 0
    for idx in range(len(out)):
        fname = str(out.at[idx, "Nama File"])
        key_exact = Path(fname).name.lower()
        key_stem = Path(fname).stem.lower()
        coords = csv_mapping.get(key_exact) or csv_mapping.get(key_stem)
        if coords is not None:
            out.at[idx, "Latitude"] = coords[0]
            out.at[idx, "Longitude"] = coords[1]
            out.at[idx, "Sumber"] = "posisi perkiraan (CSV)"
            updated += 1
    return out, updated


def evaluate_batch_coord_df(
    coord_df: pd.DataFrame,
    non_geo_items: list[dict[str, Any]],
    study_gdf: gpd.GeoDataFrame | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Validasi tabel koordinat (Shapely & duplikat titik) serta bangun marker tanpa menumpuk titik sama."""
    region_geoms, _ = get_region_geometries_and_centroids(study_gdf)
    item_lookup = {str(it["filename"]): it for it in non_geo_items}

    evaluated = coord_df.copy()
    coord_counts: dict[tuple[float, float], int] = {}
    parsed_rows: list[tuple[int, str, float | None, float | None, bool, str | None]] = []

    for idx in range(len(evaluated)):
        fname = str(evaluated.at[idx, "Nama File"])
        lat_val = pd.to_numeric(evaluated.at[idx, "Latitude"], errors="coerce")
        lon_val = pd.to_numeric(evaluated.at[idx, "Longitude"], errors="coerce")

        if pd.isna(lat_val) and pd.isna(lon_val):
            parsed_rows.append((idx, fname, None, None, False, None))
            continue

        if pd.isna(lat_val) or pd.isna(lon_val):
            parsed_rows.append((idx, fname, None, None, False, "Lengkapi kedua kolom Latitude & Longitude"))
            continue

        lat_f, lon_f = float(lat_val), float(lon_val)
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            parsed_rows.append((idx, fname, None, None, False, "Koordinat di luar rentang (-90..90, -180..180)"))
            continue

        key = (round(lat_f, 6), round(lon_f, 6))
        coord_counts[key] = coord_counts.get(key, 0) + 1
        parsed_rows.append((idx, fname, lat_f, lon_f, True, None))

    global_warnings: list[str] = []
    has_duplicates = any(cnt > 1 for cnt in coord_counts.values())
    if has_duplicates:
        global_warnings.append(DUPLICATE_LOCATION_WARNING)

    # Kelompokkan item valid menurut titik agar tidak menumpuk marker di koordinat persis sama
    grouped_by_point: dict[tuple[float, float], list[dict[str, Any]]] = {}

    for idx, fname, lat_f, lon_f, is_valid, invalid_reason in parsed_rows:
        if not is_valid:
            evaluated.at[idx, "Status"] = invalid_reason or "Koordinat kosong (tidak ditampilkan)"
            continue

        assert lat_f is not None and lon_f is not None
        key = (round(lat_f, 6), round(lon_f, 6))
        row_notes: list[str] = []

        region_warn = validate_point_in_region(fname, lat_f, lon_f, region_geoms)
        if region_warn:
            row_notes.append(region_warn)
            if region_warn not in global_warnings:
                global_warnings.append(f"{fname}: {region_warn}")

        is_dup = coord_counts.get(key, 0) > 1
        if is_dup:
            row_notes.append(DUPLICATE_LOCATION_WARNING)

        sumber = str(evaluated.at[idx, "Sumber"] or "manual").strip()
        if row_notes:
            evaluated.at[idx, "Status"] = " | ".join(row_notes)
        elif sumber == CENTROID_SOURCE_LABEL:
            evaluated.at[idx, "Status"] = f"OK ({CENTROID_SOURCE_LABEL})"
        else:
            evaluated.at[idx, "Status"] = "OK"

        it = item_lookup.get(fname)
        if it is not None and it.get("stats") is not None:
            grouped_by_point.setdefault(key, []).append(
                {
                    "filename": fname,
                    "lat": lat_f,
                    "lon": lon_f,
                    "size_str": it["size_str"],
                    "landslide_pct": it["stats"]["landslide_pct"],
                    "blob_count": it["stats"]["blob_count"],
                    "area_ha": it["stats"]["area_ha"],
                    "coord_source": sumber,
                    "region_warning": region_warn,
                }
            )

    # Bangun daftar marker tanpa menumpuk beberapa file di satu titik yang sama
    markers: list[dict[str, Any]] = []
    for key, entries in grouped_by_point.items():
        if len(entries) == 1:
            e = entries[0]
            markers.append(
                {
                    "filename": e["filename"],
                    "lat": e["lat"],
                    "lon": e["lon"],
                    "size_str": e["size_str"],
                    "landslide_pct": e["landslide_pct"],
                    "blob_count": e["blob_count"],
                    "area_ha": e["area_ha"],
                    "coord_source": e["coord_source"],
                    "warning": e["region_warning"],
                    "grouped_entries": None,
                }
            )
        else:
            # Gabungkan menjadi 1 marker informatif di titik bersama + peringatan wajib
            avg_pct = float(np.mean([e["landslide_pct"] for e in entries]))
            markers.append(
                {
                    "filename": f"{len(entries)} berkas di titik sama",
                    "lat": entries[0]["lat"],
                    "lon": entries[0]["lon"],
                    "size_str": "-",
                    "landslide_pct": avg_pct,
                    "blob_count": sum(int(e["blob_count"]) for e in entries),
                    "area_ha": None,
                    "coord_source": entries[0]["coord_source"],
                    "warning": DUPLICATE_LOCATION_WARNING,
                    "grouped_entries": entries,
                }
            )

    return evaluated, markers, global_warnings


def bounds_from_center_and_width(
    center_lat: float,
    center_lon: float,
    area_width_m: float,
    img_height: int,
    img_width: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Hitung bounding box ((south, west), (north, east)) dari titik tengah & lebar area (meter)."""
    if not (-90.0 <= center_lat <= 90.0):
        raise ValueError("Latitude harus berada di antara -90 dan 90 derajat.")
    if not (-180.0 <= center_lon <= 180.0):
        raise ValueError("Longitude harus berada di antara -180 dan 180 derajat.")
    if area_width_m <= 0:
        raise ValueError("Lebar area (meter) harus lebih besar dari 0.")

    aspect_hw = img_height / max(img_width, 1)
    area_height_m = float(area_width_m) * aspect_hw
    half_x = float(area_width_m) / 2.0
    half_y = area_height_m / 2.0

    east_lon, _, _ = _GEOD_WGS84.fwd(center_lon, center_lat, 90.0, half_x)
    west_lon, _, _ = _GEOD_WGS84.fwd(center_lon, center_lat, 270.0, half_x)
    _, north_lat, _ = _GEOD_WGS84.fwd(center_lon, center_lat, 0.0, half_y)
    _, south_lat, _ = _GEOD_WGS84.fwd(center_lon, center_lat, 180.0, half_y)

    return ((float(south_lat), float(west_lon)), (float(north_lat), float(east_lon)))


def validate_manual_bbox(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Validasi dan kembalikan bounding box ((south, west), (north, east))."""
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError("Batas latitude tidak valid (pastikan -90 <= min_lat < max_lat <= 90).")
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError("Batas longitude tidak valid (pastikan -180 <= min_lon < max_lon <= 180).")
    return ((float(min_lat), float(min_lon)), (float(max_lat), float(max_lon)))


def bounds_center(bounds: tuple[tuple[float, float], tuple[float, float]]) -> tuple[float, float]:
    """Hitung titik tengah (lat, lon) dari bounding box ((south, west), (north, east))."""
    (south, west), (north, east) = bounds
    return ((south + north) / 2.0, (west + east) / 2.0)


def _severity_color(landslide_pct: float) -> str:
    """Pilih warna marker lembut sesuai persentase area longsor."""
    if landslide_pct < 5.0:
        return "green"
    if landslide_pct < 20.0:
        return "orange"
    return "red"


def _build_marker_popup_html(item: dict[str, Any]) -> str:
    """Bangun HTML popup informatif untuk marker titik (EXIF GPS, posisi perkiraan, atau batch)."""
    grouped = item.get("grouped_entries")
    warning_txt = item.get("warning")

    warn_block = ""
    if warning_txt:
        warn_block = (
            f"<div style='margin-top:6px;padding:6px 8px;background:#FEF9E7;"
            f"border:1px solid #F5E6A8;border-radius:6px;color:#7A5C00;font-size:11px;'>"
            f"<strong>Peringatan:</strong> {html.escape(str(warning_txt))}</div>"
        )

    if grouped:
        items_li = []
        for g in grouped:
            sub_warn = (
                f" <span style='color:#B45309;'>({html.escape(g['region_warning'])})</span>"
                if g.get("region_warning")
                else ""
            )
            items_li.append(
                f"<li><strong>{html.escape(g['filename'])}</strong> — "
                f"{g['landslide_pct']:.2f}% ({g['blob_count']} blob){sub_warn}</li>"
            )
        return (
            "<div style='font-family:Inter,sans-serif;font-size:12px;color:#0F172A;'>"
            f"<strong>{len(grouped)} berkas berbagi koordinat ({item['lat']:.5f}, {item['lon']:.5f})</strong>"
            f"<div style='color:#475569;font-size:11px;margin-top:2px;'>"
            f"Sumber: {html.escape(str(item.get('coord_source') or '-'))}</div>"
            f"{warn_block}"
            f"<ul style='padding-left:16px;margin:6px 0 0 0;'>{''.join(items_li)}</ul>"
            "</div>"
        )

    pct = float(item.get("landslide_pct", 0.0))
    area_ha = item.get("area_ha")
    luas_txt = f"<br>Estimasi luas: <strong>{area_ha:.2f} ha</strong>" if area_ha is not None else ""
    status_txt = html.escape(str(item.get("georef_status") or item.get("coord_source") or "-"))
    crs_txt = html.escape(str(item.get("crs") or "-"))

    return (
        f"<div style='font-family:Inter,sans-serif;font-size:12px;color:#0F172A;'>"
        f"<strong>{html.escape(str(item.get('filename', 'Citra')))}</strong><br>"
        f"Status: {status_txt}<br>"
        f"CRS: {crs_txt}<br>"
        f"Area longsor: <strong>{pct:.2f}%</strong><br>"
        f"Jumlah blob: <strong>{item.get('blob_count', 0)}</strong>"
        f"{luas_txt}{warn_block}"
        f"</div>"
    )


def _png_bytes_to_data_uri(png_bytes: bytes) -> str:
    """Konversi bytes PNG menjadi data URI base64 untuk Folium ImageOverlay."""
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_interactive_map(
    study_gdf: gpd.GeoDataFrame | None = None,
    overlay_mask: np.ndarray | None = None,
    overlay_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    overlay_label: str = "Hasil Deteksi Tunggal",
    overlay_stats: dict[str, Any] | None = None,
    overlay_warning: str | None = None,
    georef_overlays: list[dict[str, Any]] | None = None,
    batch_markers: list[dict[str, Any]] | None = None,
    terrain_map: dict[str, dict[str, Any]] | None = None,
    terrain_opacities: dict[str, float] | None = None,
    contours_by_region: dict[str, dict[str, Any]] | None = None,
    clicked_point: tuple[float, float] | None = None,
    profile_points: list[tuple[float, float]] | None = None,
    fit_bounds_override: tuple[tuple[float, float], tuple[float, float]] | None = None,
    center: tuple[float, float] | None = None,
    zoom_start: int | None = None,
) -> folium.Map:
    """Bangun peta interaktif Folium dengan basemap satelit Esri, layer terrain DEM, dan deteksi."""
    if center is not None:
        map_center = list(center)
        default_zoom = zoom_start or 13
    elif georef_overlays:
        first_b = georef_overlays[0]["bounds_folium"]
        map_center = list(bounds_center(first_b))
        default_zoom = zoom_start or 14
    elif overlay_bounds is not None:
        map_center = list(bounds_center(overlay_bounds))
        default_zoom = zoom_start or 14
    elif batch_markers:
        lats = [m["lat"] for m in batch_markers]
        lons = [m["lon"] for m in batch_markers]
        map_center = [float(np.mean(lats)), float(np.mean(lons))]
        default_zoom = zoom_start or 9
    elif study_gdf is not None and not study_gdf.empty:
        minx, miny, maxx, maxy = study_gdf.total_bounds
        map_center = [float((miny + maxy) / 2.0), float((minx + maxx) / 2.0)]
        default_zoom = zoom_start or 6
    else:
        map_center = [-4.5, 118.0]
        default_zoom = zoom_start or 5

    fmap = folium.Map(
        location=map_center,
        zoom_start=default_zoom,
        tiles=None,
        control_scale=True,
    )

    # Basemap tunggal Citra Satelit (Esri World Imagery)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Citra Satelit (Esri World Imagery)",
        control=False,
        show=True,
    ).add_to(fmap)

    opacities = terrain_opacities or {}
    elev_op = float(opacities.get("elevasi", 0.70))
    hs_op = float(opacities.get("hillshade", 0.45))
    slope_op = float(opacities.get("slope", 0.65))
    susc_op = float(opacities.get("kerawanan", 0.60))

    # Layer-layer terrain DEM (bila tersedia) — semuanya dapat dinyalakan/dimatikan lewat LayerControl
    if terrain_map:
        elev_group = folium.FeatureGroup(name="1. Elevasi (DEM)", show=True)
        hs_group = folium.FeatureGroup(name="2. Hillshade (Relief)", show=False)
        slope_group = folium.FeatureGroup(name="3. Kemiringan Lereng (Kelas)", show=False)
        susc_group = folium.FeatureGroup(name="4. Zona Kerawanan (Indikatif Lereng)", show=False)
        contour_group = folium.FeatureGroup(name="5. Kontur Elevasi", show=False)

        for reg, tdata in terrain_map.items():
            (south, west), (north, east) = tdata["bounds_wgs84"]
            b_list = [[south, west], [north, east]]

            folium.raster_layers.ImageOverlay(
                image=_png_bytes_to_data_uri(tdata["elevation_png"]),
                bounds=b_list,
                opacity=elev_op,
                name=f"Elevasi {reg}",
            ).add_to(elev_group)

            folium.raster_layers.ImageOverlay(
                image=_png_bytes_to_data_uri(tdata["hillshade_png"]),
                bounds=b_list,
                opacity=hs_op,
                name=f"Hillshade {reg}",
            ).add_to(hs_group)

            folium.raster_layers.ImageOverlay(
                image=_png_bytes_to_data_uri(tdata["slope_png"]),
                bounds=b_list,
                opacity=slope_op,
                name=f"Kemiringan Lereng {reg}",
            ).add_to(slope_group)

            folium.raster_layers.ImageOverlay(
                image=_png_bytes_to_data_uri(tdata["susceptibility_png"]),
                bounds=b_list,
                opacity=susc_op,
                name=f"Zona Kerawanan {reg}",
            ).add_to(susc_group)

            if contours_by_region and reg in contours_by_region:
                fc = contours_by_region[reg]
                if fc and fc.get("features"):
                    folium.GeoJson(
                        fc,
                        style_function=lambda _: {
                            "color": "#E2E8F0",
                            "weight": 0.9,
                            "opacity": 0.80,
                        },
                        tooltip=folium.GeoJsonTooltip(
                            fields=["elevation"],
                            aliases=["Elevasi (m):"],
                            localize=True,
                        ),
                    ).add_to(contour_group)

                    # Tambahkan label ketinggian ringkas pada sebagian kontur agar terbaca tanpa penuh
                    step_lbl = max(1, len(fc["features"]) // 18)
                    for feat in fc["features"][::step_lbl]:
                        coords = feat.get("geometry", {}).get("coordinates", [])
                        if not coords:
                            continue
                        mid_lon, mid_lat = coords[len(coords) // 2]
                        elev_val = feat.get("properties", {}).get("elevation", 0)
                        folium.Marker(
                            location=[mid_lat, mid_lon],
                            icon=folium.DivIcon(
                                html=(
                                    f"<div style='font-size:9px;font-weight:600;color:#F8FAFC;"
                                    f"text-shadow:0 0 3px #0F172A,0 0 3px #0F172A;"
                                    f"white-space:nowrap;'>{float(elev_val):.0f}m</div>"
                                )
                            ),
                        ).add_to(contour_group)

        elev_group.add_to(fmap)
        hs_group.add_to(fmap)
        slope_group.add_to(fmap)
        susc_group.add_to(fmap)
        contour_group.add_to(fmap)

    # Layer batas wilayah studi beraksen biru navy/sky agar kontras di atas citra satelit
    if study_gdf is not None and not study_gdf.empty:
        study_group = folium.FeatureGroup(name="6. Batas Wilayah Studi", show=True)
        for _, row in study_gdf.iterrows():
            area_name = str(row.get("nama_wilayah", "Wilayah Studi"))
            source_name = str(row.get("sumber_shp", "-"))
            popup_html = (
                f"<div style='font-family:Inter,sans-serif;font-size:12px;color:#0F172A;'>"
                f"<strong>{html.escape(area_name)}</strong><br>"
                f"<span style='color:#475569;'>Sumber: {html.escape(source_name)}</span>"
                f"</div>"
            )
            geo = folium.GeoJson(
                row["geometry"].__geo_interface__,
                style_function=lambda _: {
                    "color": "#60A5FA",
                    "weight": 2.4,
                    "opacity": 0.95,
                    "fillColor": str(PALETTE["accent"]),
                    "fillOpacity": 0.10,
                },
                highlight_function=lambda _: {
                    "color": "#93C5FD",
                    "weight": 3.0,
                    "fillOpacity": 0.20,
                },
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=area_name,
            )
            geo.add_to(study_group)
        study_group.add_to(fmap)

    # Layer 7: Overlay hasil deteksi U-Net & poligonnya (mendukung banyak GeoTIFF sekaligus)
    if georef_overlays:
        overlay_group = folium.FeatureGroup(name="7. Overlay Deteksi U-Net (GeoTIFF)", show=True)
        all_south, all_west, all_north, all_east = [], [], [], []
        for ov in georef_overlays:
            rgba = create_overlay_rgba(ov["mask"])
            (south, west), (north, east) = ov["bounds_folium"]
            all_south.append(south)
            all_west.append(west)
            all_north.append(north)
            all_east.append(east)

            fname = str(ov.get("filename", "GeoTIFF"))
            g_info = ov.get("georef", {})
            st_d = ov.get("stats") or {}
            pct = float(st_d.get("landslide_pct", 0.0))
            blobs = int(st_d.get("blob_count", 0))
            area_ha = st_d.get("area_ha")
            crs_txt = html.escape(str(g_info.get("crs") or "-"))
            luas_txt = f"<br>Estimasi luas: <strong>{area_ha:.2f} ha</strong>" if area_ha is not None else ""
            dup_warn = (
                f"<div style='margin-top:6px;padding:5px 7px;background:#FEF9E7;border:1px solid #F5E6A8;"
                f"border-radius:5px;color:#7A5C00;font-size:11px;'>{html.escape(ov['warning'])}</div>"
                if ov.get("warning")
                else ""
            )

            folium.raster_layers.ImageOverlay(
                image=rgba,
                bounds=[[south, west], [north, east]],
                opacity=1.0,
                interactive=True,
                cross_origin=False,
                name=fname,
            ).add_to(overlay_group)

            # Tampilkan poligon vektor deteksi bila tersedia, plus bingkai batas citra
            poly_gdf = ov.get("polygons_gdf")
            if poly_gdf is not None and not poly_gdf.empty:
                folium.GeoJson(
                    poly_gdf.__geo_interface__,
                    style_function=lambda _: {
                        "color": str(PALETTE["landslide"]),
                        "weight": 1.6,
                        "fillColor": str(PALETTE["landslide"]),
                        "fillOpacity": 0.20,
                    },
                ).add_to(overlay_group)

            rect_popup = (
                f"<div style='font-family:Inter,sans-serif;font-size:12px;color:#0F172A;'>"
                f"<strong>{html.escape(fname)}</strong><br>"
                f"Status: Bergeoreferensi<br>"
                f"CRS: {crs_txt}<br>"
                f"Area longsor: <strong>{pct:.2f}%</strong><br>"
                f"Jumlah blob: <strong>{blobs}</strong>"
                f"{luas_txt}{dup_warn}</div>"
            )
            folium.Rectangle(
                bounds=[[south, west], [north, east]],
                color=str(PALETTE["landslide"]),
                weight=1.8,
                dash_array="4 4",
                fill=False,
                popup=folium.Popup(rect_popup, max_width=290),
                tooltip=f"{fname} ({pct:.1f}%)",
            ).add_to(overlay_group)

        overlay_group.add_to(fmap)
        if fit_bounds_override is None and all_south:
            fmap.fit_bounds([[min(all_south), min(all_west)], [max(all_north), max(all_east)]])
    elif overlay_mask is not None and overlay_bounds is not None:
        rgba = create_overlay_rgba(overlay_mask)
        (south, west), (north, east) = overlay_bounds
        overlay_group = folium.FeatureGroup(name="7. Overlay Deteksi U-Net (GeoTIFF)", show=True)

        folium.raster_layers.ImageOverlay(
            image=rgba,
            bounds=[[south, west], [north, east]],
            opacity=1.0,
            interactive=True,
            cross_origin=False,
            name=overlay_label,
        ).add_to(overlay_group)

        stats_lines = ""
        if overlay_stats:
            pct = overlay_stats.get("landslide_pct", 0.0)
            blobs = overlay_stats.get("blob_count", 0)
            area_ha = overlay_stats.get("area_ha")
            luas_txt = f"<br>Estimasi luas: <strong>{area_ha:.2f} ha</strong>" if area_ha is not None else ""
            stats_lines = f"<br>Area longsor: <strong>{pct:.2f}%</strong><br>Jumlah blob: <strong>{blobs}</strong>{luas_txt}"

        warn_block = (
            f"<div style='margin-top:6px;padding:6px 8px;background:#FEF9E7;"
            f"border:1px solid #F5E6A8;border-radius:6px;color:#7A5C00;font-size:11px;'>"
            f"{html.escape(overlay_warning)}</div>"
            if overlay_warning
            else ""
        )

        rect_popup = (
            f"<div style='font-family:Inter,sans-serif;font-size:12px;color:#0F172A;'>"
            f"<strong>{html.escape(overlay_label)}</strong>{stats_lines}{warn_block}"
            f"</div>"
        )
        folium.Rectangle(
            bounds=[[south, west], [north, east]],
            color=str(PALETTE["landslide"]),
            weight=1.8,
            dash_array="4 4",
            fill=False,
            popup=folium.Popup(rect_popup, max_width=280),
        ).add_to(overlay_group)

        overlay_group.add_to(fmap)
        if fit_bounds_override is None:
            fmap.fit_bounds([[south, west], [north, east]])

    # Layer marker cluster untuk hasil batch
    if batch_markers:
        cluster = MarkerCluster(name="Marker Hasil Batch").add_to(fmap)
        for item in batch_markers:
            pct = float(item.get("landslide_pct", 0.0))
            has_warning = bool(item.get("warning"))
            color = _severity_color(pct)
            icon_name = "exclamation-sign" if has_warning else "info-sign"
            popup_html = _build_marker_popup_html(item)

            tooltip_txt = (
                f"{item.get('filename', 'Citra')} — {item['warning']}"
                if has_warning
                else f"{item.get('filename', 'Citra')} ({pct:.1f}%)"
            )
            folium.Marker(
                location=[float(item["lat"]), float(item["lon"])],
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=tooltip_txt,
                icon=folium.Icon(color=color, icon=icon_name),
            ).add_to(cluster)

    # Penanda titik klik inspeksi atau garis profil elevasi
    if clicked_point is not None:
        folium.CircleMarker(
            location=[float(clicked_point[0]), float(clicked_point[1])],
            radius=6,
            color="#FFFFFF",
            weight=2,
            fill=True,
            fill_color=str(PALETTE["accent"]),
            fill_opacity=0.95,
            tooltip="Titik Inspeksi Terrain",
        ).add_to(fmap)

    if profile_points:
        for idx_pt, (plat, plon) in enumerate(profile_points[:2]):
            lbl_pt = "Titik A" if idx_pt == 0 else "Titik B"
            folium.CircleMarker(
                location=[float(plat), float(plon)],
                radius=6,
                color="#FFFFFF",
                weight=2,
                fill=True,
                fill_color="#F59E0B" if idx_pt == 0 else "#1E3A8A",
                fill_opacity=1.0,
                tooltip=lbl_pt,
            ).add_to(fmap)
        if len(profile_points) >= 2:
            folium.PolyLine(
                locations=[[float(p[0]), float(p[1])] for p in profile_points[:2]],
                color="#F59E0B",
                weight=3.0,
                dash_array="6 4",
                tooltip="Garis Profil Elevasi",
            ).add_to(fmap)

    if fit_bounds_override is not None:
        (s_ov, w_ov), (n_ov, e_ov) = fit_bounds_override
        fmap.fit_bounds([[s_ov, w_ov], [n_ov, e_ov]])

    # Mini-map & kontrol layer
    MiniMap(toggle_display=True, position="bottomright").add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
