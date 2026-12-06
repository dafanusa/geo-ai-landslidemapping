"""Pemeriksa otomatis metadata georeferensi citra (GeoTIFF, GCP, RPC, World File, EXIF GPS)."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any
import warnings

from affine import Affine
import geopandas as gpd
import numpy as np
from PIL import ExifTags, Image, UnidentifiedImageError
from pyproj import CRS, Geod
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from shapely.geometry import Point

from core.config import get_shapefile_dir

_GEOD_WGS84 = Geod(ellps="WGS84")
_WORLD_FILE_EXTS = (".tfw", ".tifw", ".wld", ".jgw", ".pgw")

GEOREF_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "georeferenced": ("Bergeoreferensi", "green"),
    "gcps": ("Perlu pemrosesan", "yellow"),
    "rpc": ("Perlu pemrosesan", "yellow"),
    "exif_gps": ("Hanya titik kamera (EXIF)", "blue"),
    "none": ("Tanpa koordinat", "gray"),
    "invalid": ("Tidak valid", "red"),
}


def _load_study_polygons_cached() -> gpd.GeoDataFrame | None:
    """Muat poligon wilayah studi Lombok & Palu secara ringan untuk cek dalam_study_area."""
    shp_dir = get_shapefile_dir()
    if shp_dir is None or not shp_dir.is_dir():
        return None
    shp_files = sorted(p for p in shp_dir.iterdir() if p.is_file() and p.suffix.lower() == ".shp")
    if not shp_files:
        return None

    frames: list[gpd.GeoDataFrame] = []
    for p in shp_files:
        try:
            gdf = gpd.read_file(p)
            if gdf.empty:
                continue
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            elif str(gdf.crs).upper() != "EPSG:4326":
                gdf = gdf.to_crs("EPSG:4326")
            low = p.stem.lower()
            label = "Lombok" if "lombok" in low else ("Palu" if "palu" in low else p.stem)
            gdf = gdf.copy()
            gdf["wilayah_label"] = label
            frames.append(gdf[["wilayah_label", "geometry"]])
        except Exception:
            continue

    if not frames:
        return None
    import pandas as pd

    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")


def _check_in_study_area(lat: float, lon: float, study_gdf: gpd.GeoDataFrame | None) -> tuple[bool | None, str | None]:
    """Periksa apakah titik (lat, lon) berada di dalam poligon wilayah studi (Lombok/Palu)."""
    if study_gdf is None or study_gdf.empty:
        return None, None
    pt = Point(float(lon), float(lat))
    for _, row in study_gdf.iterrows():
        geom = row.get("geometry")
        if geom is not None and geom.covers(pt):
            lbl = str(row.get("wilayah_label") or row.get("nama_wilayah") or "Wilayah Studi")
            return True, lbl
    return False, None


def _is_identity_or_pixel_transform(t: Affine | None) -> bool:
    """Kembalikan True jika transform kosong, identitas (1,0,0,0,1,0), atau flip sumbu tanpa offset."""
    if t is None:
        return True
    if t == Affine.identity():
        return True
    is_unity_scale = abs(t.a - 1.0) < 1e-9 and abs(abs(t.e) - 1.0) < 1e-9
    is_unrotated = abs(t.b) < 1e-9 and abs(t.d) < 1e-9
    is_zero_origin = abs(t.c) < 1e-9 and abs(t.f) < 1e-9
    return bool(is_unity_scale and is_unrotated and is_zero_origin)


def _format_crs_str(crs_obj: Any) -> str | None:
    if crs_obj is None:
        return None
    try:
        epsg = crs_obj.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
    except Exception:
        pass
    try:
        return str(crs_obj)
    except Exception:
        return None


def _parse_world_file_text(text: str) -> Affine | None:
    """Parse berkas world file 6 baris (A, D, B, E, C, F) menjadi Affine GDAL (sudut piksel)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return None
    try:
        a, d, b, e, c_center, f_center = (float(lines[i]) for i in range(6))
    except ValueError:
        return None

    # Baris 5 & 6 world file adalah pusat piksel kiri-atas; geser ke sudut kiri-atas untuk Affine
    c_corner = c_center - 0.5 * a - 0.5 * b
    f_corner = f_center - 0.5 * d - 0.5 * e
    return Affine(a, b, c_corner, d, e, f_corner)


def _find_companion_world_and_prj(
    file_bytes_or_path: bytes | str | Path,
    filename: str,
    companion_files: dict[str, bytes] | None,
) -> tuple[Affine | None, Any | None, list[str]]:
    """Cari file pendamping (.tfw/.tifw/.wld dan .prj) dari disk atau upload multi-file."""
    stem_low = Path(filename).stem.lower()
    world_transform: Affine | None = None
    prj_crs: Any | None = None
    notes: list[str] = []

    candidates: dict[str, bytes] = {}
    if companion_files:
        for cname, cbytes in companion_files.items():
            candidates[Path(cname).name.lower()] = cbytes
    elif isinstance(file_bytes_or_path, (str, Path)):
        src_path = Path(file_bytes_or_path)
        if src_path.parent.is_dir():
            for sib in src_path.parent.iterdir():
                if sib.is_file() and sib.stem.lower() == stem_low:
                    suf = sib.suffix.lower()
                    if suf in _WORLD_FILE_EXTS or suf == ".prj":
                        try:
                            candidates[sib.name.lower()] = sib.read_bytes()
                        except OSError:
                            pass

    for ext in _WORLD_FILE_EXTS:
        key = f"{stem_low}{ext}"
        if key in candidates:
            parsed = _parse_world_file_text(candidates[key].decode("utf-8", errors="ignore"))
            if parsed is not None:
                world_transform = parsed
                notes.append(f"Transform dibaca dari world file ({key}).")
                break

    prj_key = f"{stem_low}.prj"
    if prj_key in candidates:
        wkt_txt = candidates[prj_key].decode("utf-8", errors="ignore").strip()
        if wkt_txt:
            try:
                py_crs = CRS.from_user_input(wkt_txt)
                prj_crs = rasterio.crs.CRS.from_wkt(py_crs.to_wkt())
                notes.append(f"CRS dibaca dari file pendamping ({prj_key}).")
            except Exception:
                notes.append(f"File {prj_key} ditemukan tetapi CRS tidak dapat diparsing.")

    return world_transform, prj_crs, notes


def _ratio_to_float(val: Any) -> float:
    """Konversi nilai rasional EXIF (IFDRational / tuple (num, den) / float) menjadi float."""
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if float(den) != 0 else float("nan")
    return float(val)


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    """Konversi koordinat EXIF DMS + referensi (N/S/E/W) ke derajat desimal."""
    try:
        if len(dms) != 3:
            return None
        deg = _ratio_to_float(dms[0])
        minutes = _ratio_to_float(dms[1])
        seconds = _ratio_to_float(dms[2])
        if any(math.isnan(v) or math.isinf(v) for v in (deg, minutes, seconds)):
            return None
        dec = abs(deg) + abs(minutes) / 60.0 + abs(seconds) / 3600.0
        ref_str = ref.decode("ascii", "ignore").strip().upper() if isinstance(ref, bytes) else str(ref).strip().upper()
        if ref_str in ("S", "W"):
            dec = -dec
        return dec
    except Exception:
        return None


def _extract_exif_gps(file_bytes_or_path: bytes | str | Path) -> tuple[float, float] | None:
    """Ekstrak koordinat tunggal (lat, lon) dari metadata EXIF GPS memakai Pillow."""
    try:
        src: Any = io.BytesIO(file_bytes_or_path) if isinstance(file_bytes_or_path, (bytes, bytearray)) else file_bytes_or_path
        with Image.open(src) as im:
            gps_info: dict[Any, Any] | None = None
            exif = im.getexif()
            if exif:
                gps_ifd_id = getattr(ExifTags.IFD, "GPSInfo", 0x8825)
                raw_gps = exif.get_ifd(gps_ifd_id)
                if raw_gps:
                    gps_info = {ExifTags.GPSTAGS.get(k, k): v for k, v in raw_gps.items()}

            if not gps_info and hasattr(im, "_getexif"):
                legacy_exif = im._getexif() or {}
                for tag_id, val in legacy_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                    if tag_name == "GPSInfo" and isinstance(val, dict):
                        gps_info = {ExifTags.GPSTAGS.get(k, k): v for k, v in val.items()}
                        break

            if not gps_info:
                return None

            lat = _dms_to_decimal(gps_info.get("GPSLatitude"), gps_info.get("GPSLatitudeRef"))
            lon = _dms_to_decimal(gps_info.get("GPSLongitude"), gps_info.get("GPSLongitudeRef"))
            if lat is None or lon is None:
                return None
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            return float(lat), float(lon)
    except Exception:
        return None


def _estimate_pixel_size_and_area(
    bounds_native: tuple[float, float, float, float],
    bounds_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    crs_obj: Any,
    transform: Affine,
) -> tuple[float | None, float | None]:
    """Hitung perkiraan ukuran piksel (meter) dan luas cakupan (km2)."""
    min_lon, min_lat, max_lon, max_lat = bounds_wgs84
    c_lat = (min_lat + max_lat) / 2.0
    c_lon = (min_lon + max_lon) / 2.0

    # Luas cakupan perkiraan via geodesik WGS84 (meter -> km2)
    _, _, width_m = _GEOD_WGS84.inv(min_lon, c_lat, max_lon, c_lat)
    _, _, height_m = _GEOD_WGS84.inv(c_lon, min_lat, c_lon, max_lat)
    area_km2 = abs(float(width_m) * float(height_m)) / 1_000_000.0

    pixel_size_m: float | None = None
    try:
        py_crs = CRS.from_user_input(crs_obj.to_wkt())
        if py_crs.is_projected:
            # Gunakan unit faktor proyeksi ke meter
            unit_factor = float(py_crs.axis_info[0].unit_conversion_factor or 1.0)
            px_x = math.hypot(transform.a, transform.b) * unit_factor
            px_y = math.hypot(transform.d, transform.e) * unit_factor
            pixel_size_m = float((px_x + px_y) / 2.0)
        else:
            px_x = abs(float(width_m)) / max(width, 1)
            px_y = abs(float(height_m)) / max(height, 1)
            pixel_size_m = float((px_x + px_y) / 2.0)
    except Exception:
        px_x = abs(float(width_m)) / max(width, 1)
        px_y = abs(float(height_m)) / max(height, 1)
        pixel_size_m = float((px_x + px_y) / 2.0)

    return pixel_size_m, area_km2


def _validate_and_populate_georef(
    base_info: dict[str, Any],
    crs_obj: Any,
    transform: Affine,
    width: int,
    height: int,
    study_gdf: gpd.GeoDataFrame | None,
) -> dict[str, Any]:
    """Validasi bounds georeferensi, reproyeksi ke EPSG:4326, hitung resolusi, dan cek wilayah studi."""
    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)
    min_x, max_x = min(left, right), max(left, right)
    min_y, max_y = min(bottom, top), max(bottom, top)
    bounds_native = (float(min_x), float(min_y), float(max_x), float(max_y))

    # Tolak koordinat piksel murni pada CRS geografis (0..lebar / 0..tinggi)
    try:
        py_crs = CRS.from_user_input(crs_obj.to_wkt())
        if py_crs.is_geographic:
            is_pixel_bounds = (
                abs(min_x) < 1e-6
                and abs(max_x - width) < 1e-6
                and (abs(min_y) < 1e-6 and abs(max_y - height) < 1e-6 or abs(max_y) < 1e-6 and abs(abs(min_y) - height) < 1e-6)
            )
            if is_pixel_bounds:
                base_info["status"] = "none"
                base_info["crs"] = _format_crs_str(crs_obj)
                base_info["keterangan"] = (
                    "Citra tidak memiliki koordinat geografis valid (bounds menyerupai indeks piksel 0..lebar / 0..tinggi)."
                )
                base_info["peringatan"].append(
                    "CRS geografis dengan bounds 0..lebar / 0..tinggi dianggap TIDAK bergeoreferensi."
                )
                return base_info
    except Exception:
        pass

    # Reproyeksi bounds ke EPSG:4326 dan validasi rentang
    try:
        west, south, east, north = transform_bounds(crs_obj, "EPSG:4326", *bounds_native, densify_pts=21)
    except Exception as exc:
        base_info["status"] = "none"
        base_info["crs"] = _format_crs_str(crs_obj)
        base_info["keterangan"] = "Gagal mereproyeksikan bounds ke EPSG:4326."
        base_info["peringatan"].append(f"Reproyeksi bounds ditolak: {exc}")
        return base_info

    vals = (west, south, east, north)
    valid_nums = all(isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v) for v in vals)
    valid_range = valid_nums and (-180.0 <= west < east <= 180.0) and (-90.0 <= south < north <= 90.0)

    if not valid_range:
        base_info["status"] = "none"
        base_info["crs"] = _format_crs_str(crs_obj)
        base_info["keterangan"] = "Bounds koordinat tidak valid dan ditolak sebagai non-georeferensi."
        base_info["peringatan"].append(
            "Bounds WGS84 hasil reproyeksi bernilai NaN/inf, di luar rentang (-90..90 / -180..180), atau lebar/tinggi nol."
        )
        return base_info

    bounds_wgs84 = (float(west), float(south), float(east), float(north))
    c_lat = (south + north) / 2.0
    c_lon = (west + east) / 2.0
    px_m, area_km2 = _estimate_pixel_size_and_area(bounds_native, bounds_wgs84, width, height, crs_obj, transform)

    in_study, study_match = _check_in_study_area(c_lat, c_lon, study_gdf)
    if in_study is False:
        base_info["peringatan"].append("Lokasi di luar wilayah studi model (Lombok/Palu), hasil bersifat indikatif.")

    base_info.update(
        {
            "status": "georeferenced",
            "crs": _format_crs_str(crs_obj),
            "crs_wkt": crs_obj.to_wkt(),
            "transform_native": [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f],
            "bounds_native": bounds_native,
            "bounds_wgs84": bounds_wgs84,
            "center_lat": float(c_lat),
            "center_lon": float(c_lon),
            "pixel_size_m": px_m,
            "area_km2": area_km2,
            "dalam_study_area": in_study,
            "study_area_match": study_match,
            "keterangan": (
                "Bergeoreferensi (dari world file)"
                if base_info.get("world_file_source")
                else "Citra bergeoreferensi dengan CRS dan transformasi spasial valid."
            ),
        }
    )
    return base_info


def inspect_georef(
    file_bytes_or_path: bytes | str | Path,
    filename: str,
    companion_files: dict[str, bytes] | None = None,
    study_gdf: gpd.GeoDataFrame | None = None,
) -> dict[str, Any]:
    """Periksa metadata georeferensi citra secara ringan tanpa membaca seluruh array piksel.

    Urutan pemeriksaan: GeoTIFF (CRS + non-identity transform) -> GCP -> RPC ->
    file pendamping (.tfw/.tifw/.wld + .prj) -> EXIF GPS (Pillow) -> none / invalid.
    """
    info: dict[str, Any] = {
        "filename": filename,
        "status": "none",
        "crs": None,
        "crs_wkt": None,
        "transform_native": None,
        "bounds_native": None,
        "bounds_wgs84": None,  # (min_lon, min_lat, max_lon, max_lat)
        "center_lat": None,
        "center_lon": None,
        "pixel_size_m": None,
        "area_km2": None,
        "width": None,
        "height": None,
        "bands": None,
        "dtype": None,
        "simulasi": False,
        "simulasi_note": None,
        "world_file_source": False,
        "dalam_study_area": None,
        "study_area_match": None,
        "keterangan": "",
        "peringatan": [],
    }

    if study_gdf is None:
        study_gdf = _load_study_polygons_cached()

    raster_opened = False
    src_crs = None
    src_transform: Affine | None = None
    src_gcps: tuple[list[Any], Any] = ([], None)
    src_rpcs = None
    tags: dict[str, Any] = {}

    # 1. Coba buka metadata dengan rasterio (MemoryFile untuk bytes) tanpa membaca piksel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        try:
            if isinstance(file_bytes_or_path, (bytes, bytearray)):
                if not file_bytes_or_path:
                    info["status"] = "invalid"
                    info["keterangan"] = f"Berkas '{filename}' kosong."
                    return info
                with MemoryFile(bytes(file_bytes_or_path)) as mem:
                    with mem.open() as src:
                        raster_opened = True
                        info["width"] = int(src.width)
                        info["height"] = int(src.height)
                        info["bands"] = int(src.count)
                        info["dtype"] = str(src.dtypes[0]) if src.dtypes else "unknown"
                        src_crs = src.crs
                        src_transform = src.transform
                        src_gcps = src.gcps
                        src_rpcs = src.rpcs
                        tags = src.tags()
            else:
                path_obj = Path(file_bytes_or_path)
                if not path_obj.is_file():
                    info["status"] = "invalid"
                    info["keterangan"] = f"Berkas '{filename}' tidak ditemukan."
                    return info
                with rasterio.open(path_obj) as src:
                    raster_opened = True
                    info["width"] = int(src.width)
                    info["height"] = int(src.height)
                    info["bands"] = int(src.count)
                    info["dtype"] = str(src.dtypes[0]) if src.dtypes else "unknown"
                    src_crs = src.crs
                    src_transform = src.transform
                    src_gcps = src.gcps
                    src_rpcs = src.rpcs
                    tags = src.tags()
        except Exception:
            raster_opened = False

    # Jika rasterio gagal, coba buka header gambar via Pillow
    if not raster_opened:
        try:
            src_pil: Any = (
                io.BytesIO(file_bytes_or_path)
                if isinstance(file_bytes_or_path, (bytes, bytearray))
                else file_bytes_or_path
            )
            with Image.open(src_pil) as im:
                im.verify()
            src_pil2: Any = (
                io.BytesIO(file_bytes_or_path)
                if isinstance(file_bytes_or_path, (bytes, bytearray))
                else file_bytes_or_path
            )
            with Image.open(src_pil2) as im2:
                info["width"], info["height"] = int(im2.width), int(im2.height)
                info["bands"] = len(im2.getbands())
                info["dtype"] = "uint8"
        except (UnidentifiedImageError, OSError, ValueError, Exception):
            info["status"] = "invalid"
            info["keterangan"] = f"Berkas '{filename}' rusak atau bukan citra yang valid."
            return info

    # Cek tag simulasi secara internal tanpa memunculkan label/peringatan yang mengganggu di UI
    if str(tags.get("GEOREFERENCE", "")).strip() == "SIMULATED_FOR_DEMO":
        info["simulasi"] = True
        info["simulasi_note"] = str(tags.get("NOTE") or "") or None

    w = int(info["width"] or 0)
    h = int(info["height"] or 0)
    if w <= 0 or h <= 0:
        info["status"] = "invalid"
        info["keterangan"] = f"Dimensi citra '{filename}' tidak valid ({w}x{h})."
        return info

    # 2. GeoTIFF dengan CRS tidak None dan transform bukan identity
    if src_crs is not None and not _is_identity_or_pixel_transform(src_transform):
        assert src_transform is not None
        return _validate_and_populate_georef(info, src_crs, src_transform, w, h, study_gdf)

    # 3. Periksa GCP dan RPC
    gcp_list, gcp_crs = src_gcps if isinstance(src_gcps, tuple) else ([], None)
    if gcp_list and gcp_crs is not None:
        info["status"] = "gcps"
        info["crs"] = _format_crs_str(gcp_crs)
        info["keterangan"] = f"Citra memiliki {len(gcp_list)} titik kontrol (GCP) dan memerlukan orthorektifikasi/warp."
        info["peringatan"].append(
            "Citra hanya memiliki GCP; perlu proses orthorektifikasi/warp sebelum overlay akurat di peta."
        )
        return info

    if src_rpcs is not None:
        info["status"] = "rpc"
        info["crs"] = _format_crs_str(src_crs) or "EPSG:4326 (RPC)"
        info["keterangan"] = "Citra memiliki koefisien RPC dan memerlukan orthorektifikasi/warp."
        info["peringatan"].append(
            "Citra hanya memiliki RPC; perlu proses orthorektifikasi/warp sebelum overlay akurat di peta."
        )
        return info

    # 4. Periksa file pendamping world file (.tfw/.tifw/.wld) dan .prj
    wf_transform, prj_crs, wf_notes = _find_companion_world_and_prj(file_bytes_or_path, filename, companion_files)
    if wf_transform is not None:
        info["peringatan"].extend(wf_notes)
        effective_crs = prj_crs or src_crs
        if effective_crs is not None and not _is_identity_or_pixel_transform(wf_transform):
            info["world_file_source"] = True
            return _validate_and_populate_georef(info, effective_crs, wf_transform, w, h, study_gdf)
        info["status"] = "none"
        info["keterangan"] = "World file ditemukan tanpa berkas .prj (CRS tidak diketahui)."
        info["peringatan"].append(
            "World file tanpa .prj tidak dapat diproyeksikan ke koordinat geografis secara aman."
        )
        return info

    # 5. Periksa EXIF GPS (Pillow)
    exif_coords = _extract_exif_gps(file_bytes_or_path)
    if exif_coords is not None:
        lat, lon = exif_coords
        in_study, study_match = _check_in_study_area(lat, lon, study_gdf)
        info["status"] = "exif_gps"
        info["crs"] = "EPSG:4326 (EXIF GPS)"
        info["center_lat"] = lat
        info["center_lon"] = lon
        info["dalam_study_area"] = in_study
        info["study_area_match"] = study_match
        info["keterangan"] = "Titik posisi kamera dari EXIF GPS tersedia (tanpa batas area piksel)."
        info["peringatan"].append(
            "EXIF GPS hanya posisi kamera, bukan koordinat tiap piksel, sehingga TIDAK boleh dipakai untuk membuat overlay atau poligon, hanya penanda titik."
        )
        if in_study is False:
            info["peringatan"].append("Lokasi kamera di luar wilayah studi model (Lombok/Palu), hasil bersifat indikatif.")
        return info

    # 6. Tidak memiliki informasi lokasi
    info["status"] = "none"
    info["keterangan"] = (
        "Citra tidak memiliki informasi lokasi. Hasil deteksi tetap dihitung, tetapi tidak dapat ditampilkan di lokasi aslinya."
    )
    return info
