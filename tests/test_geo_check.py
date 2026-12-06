"""Pengujian unit untuk pemeriksa otomatis georeferensi (core/geo_check.py) dan ekspor vektor."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import sys

from affine import Affine
import geopandas as gpd
import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import from_origin
from shapely.geometry import Polygon

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.geo_check import inspect_georef  # noqa: E402
from core.geo_export import (  # noqa: E402
    export_polygons_csv_bytes,
    export_polygons_geojson_bytes,
    export_polygons_kml_bytes,
    export_polygons_shapefile_zip_bytes,
    extract_detection_polygons,
)


def _study_gdf_palu_lombok() -> gpd.GeoDataFrame:
    palu_poly = Polygon([(119.73, -1.47), (120.12, -1.47), (120.12, -0.61), (119.73, -0.61), (119.73, -1.47)])
    lombok_poly = Polygon([(116.16, -8.54), (116.62, -8.54), (116.62, -8.23), (116.16, -8.23), (116.16, -8.54)])
    return gpd.GeoDataFrame(
        [
            {"wilayah_label": "Palu", "geometry": palu_poly},
            {"wilayah_label": "Lombok", "geometry": lombok_poly},
        ],
        crs="EPSG:4326",
    )


def _make_tiff_bytes(
    width: int = 32,
    height: int = 32,
    crs: str | None = None,
    transform: Affine | None = None,
    tags: dict[str, str] | None = None,
    gcps: tuple[list[GroundControlPoint], str] | None = None,
) -> bytes:
    buf = io.BytesIO()
    arr = np.zeros((3, height, width), dtype=np.uint8)
    kwargs: dict[str, object] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "uint8",
    }
    if crs is not None:
        kwargs["crs"] = crs
    if transform is not None:
        kwargs["transform"] = transform
    if gcps is not None:
        kwargs["gcps"] = gcps[0]
        kwargs["crs"] = gcps[1]

    with rasterio.open(buf, "w", **kwargs) as dst:
        dst.write(arr)
        if tags:
            dst.update_tags(**tags)
    return buf.getvalue()


def _make_jpg_with_exif_gps(lat: float = -0.90, lon: float = 119.87) -> bytes:
    """Bangun JPEG di memori yang memuat EXIF GPSLatitude & GPSLongitude valid."""
    im = Image.new("RGB", (64, 64), color=(110, 120, 100))
    exif = Image.Exif()
    lat_ref = "S" if lat < 0 else "N"
    lon_ref = "W" if lon < 0 else "E"

    def _to_dms(val: float) -> tuple[float, float, float]:
        av = abs(val)
        d = int(av)
        m_float = (av - d) * 60.0
        m = int(m_float)
        s = round((m_float - m) * 60.0, 2)
        return (float(d), float(m), float(s))

    # Tag ID 0x8825 = GPSInfo IFD
    gps_ifd = {
        1: lat_ref,
        2: _to_dms(lat),
        3: lon_ref,
        4: _to_dms(lon),
    }
    exif[0x8825] = gps_ifd
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_1_geotiff_with_real_crs_and_transform() -> None:
    study_gdf = _study_gdf_palu_lombok()
    # Lokasi nyata di dalam poligon Palu (UTM 50S / EPSG:32750)
    raw = _make_tiff_bytes(
        width=64,
        height=64,
        crs="EPSG:32750",
        transform=from_origin(820000.0, 9890000.0, 3.0, 3.0),
    )
    res = inspect_georef(raw, "palu_real.tif", study_gdf=study_gdf)
    assert res["status"] == "georeferenced"
    assert res["crs"] == "EPSG:32750"
    assert res["simulasi"] is False
    assert res["bounds_wgs84"] is not None
    min_lon, min_lat, max_lon, max_lat = res["bounds_wgs84"]
    assert 119.0 < min_lon < max_lon < 121.0
    assert -2.0 < min_lat < max_lat < 0.0
    assert pytest.approx(res["pixel_size_m"], rel=1e-2) == 3.0
    assert res["dalam_study_area"] is True
    assert res["study_area_match"] == "Palu"


def test_2_tiff_without_crs() -> None:
    raw = _make_tiff_bytes(width=64, height=64, crs=None, transform=None)
    res = inspect_georef(raw, "polos.tif", study_gdf=_study_gdf_palu_lombok())
    assert res["status"] == "none"
    assert res["bounds_wgs84"] is None
    assert "tidak memiliki informasi lokasi" in res["keterangan"]


def test_3_tiff_with_crs_but_identity_transform() -> None:
    raw = _make_tiff_bytes(width=64, height=64, crs="EPSG:4326", transform=Affine.identity())
    res = inspect_georef(raw, "identity.tif", study_gdf=_study_gdf_palu_lombok())
    assert res["status"] == "none"
    assert res["bounds_wgs84"] is None

    # Cek juga kasus a=1, e=1, c=0, f=0
    raw2 = _make_tiff_bytes(width=64, height=64, crs="EPSG:4326", transform=Affine(1, 0, 0, 0, 1, 0))
    res2 = inspect_georef(raw2, "identity2.tif", study_gdf=_study_gdf_palu_lombok())
    assert res2["status"] == "none"


def test_4_geotiff_with_simulated_for_demo_tag() -> None:
    study_gdf = _study_gdf_palu_lombok()
    raw = _make_tiff_bytes(
        width=64,
        height=64,
        crs="EPSG:32750",
        transform=from_origin(831313.97, 9839788.49, 3.0, 3.0),
        tags={"GEOREFERENCE": "SIMULATED_FOR_DEMO", "NOTE": "Lokasi acak dalam study area"},
    )
    res = inspect_georef(raw, "demo.tif", study_gdf=study_gdf)
    assert res["status"] == "georeferenced"
    assert res["simulasi"] is True


def test_5_jpg_with_exif_gps() -> None:
    jpg_bytes = _make_jpg_with_exif_gps(lat=-0.95, lon=119.90)
    res = inspect_georef(jpg_bytes, "kamera_palu.jpg", study_gdf=_study_gdf_palu_lombok())
    assert res["status"] == "exif_gps"
    assert res["bounds_wgs84"] is None
    assert pytest.approx(res["center_lat"], abs=1e-3) == -0.95
    assert pytest.approx(res["center_lon"], abs=1e-3) == 119.90
    assert res["dalam_study_area"] is True
    assert any("hanya posisi kamera" in w for w in res["peringatan"])


def test_6_corrupt_invalid_file() -> None:
    res = inspect_georef(b"ini bukan berkas citra sama sekali", "rusak.tif")
    assert res["status"] == "invalid"
    assert res["bounds_wgs84"] is None


def test_extra_gcps_worldfile_outside_study_area_and_vector_exports() -> None:
    study_gdf = _study_gdf_palu_lombok()

    # GCPs -> status "gcps"
    gcps = [
        GroundControlPoint(row=0, col=0, x=116.3, y=-8.3, z=0),
        GroundControlPoint(row=0, col=32, x=116.4, y=-8.3, z=0),
        GroundControlPoint(row=32, col=32, x=116.4, y=-8.4, z=0),
    ]
    gcp_tif = _make_tiff_bytes(width=32, height=32, gcps=(gcps, "EPSG:4326"))
    res_gcp = inspect_georef(gcp_tif, "gcp.tif", study_gdf=study_gdf)
    assert res_gcp["status"] == "gcps"

    # Companion world file (.tfw) + .prj (lokasi di Jakarta -> luar study area)
    plain_tif = _make_tiff_bytes(width=32, height=32, crs=None, transform=None)
    tfw = b"0.0001\n0.0\n0.0\n-0.0001\n106.80005\n-6.20005\n"
    prj = b'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
    res_wf = inspect_georef(
        plain_tif,
        "jakarta.tif",
        companion_files={"jakarta.tfw": tfw, "jakarta.prj": prj},
        study_gdf=study_gdf,
    )
    assert res_wf["status"] == "georeferenced"
    assert res_wf["world_file_source"] is True
    assert res_wf["dalam_study_area"] is False
    assert any("di luar wilayah studi" in w for w in res_wf["peringatan"])

    # Ekspor poligon WGS84 (GeoJSON, Shapefile ZIP, KML, CSV)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:20, 8:20] = 1
    poly_wgs, is_wgs = extract_detection_polygons(mask, res_wf, "jakarta.tif")
    assert is_wgs is True and not poly_wgs.empty
    assert b"FeatureCollection" in export_polygons_geojson_bytes(poly_wgs, True)
    assert len(export_polygons_shapefile_zip_bytes(poly_wgs, "jakarta", True)) > 100
    assert b"<kml" in export_polygons_kml_bytes(poly_wgs, "jakarta.tif")
    assert b"luas_ha" in export_polygons_csv_bytes(poly_wgs)

    # Ekspor poligon koordinat piksel untuk status "none"
    res_none = inspect_georef(plain_tif, "polos.tif", study_gdf=study_gdf)
    poly_px, is_wgs_px = extract_detection_polygons(mask, res_none, "polos.tif")
    assert is_wgs_px is False and not poly_px.empty
    assert b"Koordinat Piksel" in export_polygons_geojson_bytes(poly_px, False)
    assert len(export_polygons_shapefile_zip_bytes(poly_px, "polos", False)) > 100


def test_demo_georef_file_if_present() -> None:
    demo_path = ROOT_DIR / "demo_georef" / "Palu0001.tif"
    if not demo_path.is_file():
        pytest.skip("File demo_georef/Palu0001.tif tidak tersedia.")
    res = inspect_georef(demo_path, demo_path.name)
    assert res["status"] == "georeferenced"
    assert res["simulasi"] is True
    assert res["dalam_study_area"] is True
    assert res["crs"] == "EPSG:32750"
