"""Ekspor poligon deteksi longsor ke GeoJSON, Shapefile ZIP, KML, dan CSV atribut."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
import tempfile
from typing import Any
import zipfile

from affine import Affine
import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import shape

from core.terrain import determine_utm_crs


def extract_detection_polygons(
    mask: np.ndarray,
    georef: dict[str, Any],
    filename: str,
    px_size_manual: float | None = None,
) -> tuple[gpd.GeoDataFrame | pd.DataFrame, bool]:
    """Ekstrak poligon mask longsor: dalam EPSG:4326 jika bergeoreferensi, atau koordinat piksel.

    Mengembalikan (GeoDataFrame/DataFrame poligon, is_georef_wgs84).
    """
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    status = str(georef.get("status", "none"))
    is_georef = status == "georeferenced" and georef.get("transform_native") and georef.get("crs_wkt")
    simulasi = bool(georef.get("simulasi", False))

    if is_georef:
        tr = Affine(*georef["transform_native"])
        crs_wkt = str(georef["crs_wkt"])
        geoms_native = [
            shape(geom_dict)
            for geom_dict, val in rasterio_shapes(mask_u8, mask=(mask_u8 > 0), transform=tr)
            if int(val) == 1
        ]
        if not geoms_native:
            return gpd.GeoDataFrame(columns=["id_poligon", "nama_file", "luas_ha", "geometry"], crs="EPSG:4326"), True

        gdf_native = gpd.GeoDataFrame(
            {"id_poligon": list(range(1, len(geoms_native) + 1)), "geometry": geoms_native},
            crs=crs_wkt,
        )
        gdf_4326 = gdf_native.to_crs("EPSG:4326")
        utm_crs = determine_utm_crs(gdf_4326)
        gdf_utm = gdf_4326.to_crs(utm_crs)

        areas_m2 = gdf_utm.geometry.area.astype(float)
        perims_m = gdf_utm.geometry.length.astype(float)
        centroids_4326 = gpd.GeoSeries(gdf_utm.geometry.centroid, crs=utm_crs).to_crs("EPSG:4326")

        gdf_4326["nama_file"] = filename
        gdf_4326["status_georef"] = status
        gdf_4326["crs_sumber"] = str(georef.get("crs") or "-")
        gdf_4326["simulasi"] = simulasi
        gdf_4326["sistem_koordinat"] = "EPSG:4326"
        gdf_4326["centroid_lat"] = centroids_4326.y.round(6)
        gdf_4326["centroid_lon"] = centroids_4326.x.round(6)
        gdf_4326["luas_m2"] = areas_m2.round(2)
        gdf_4326["luas_ha"] = (areas_m2 / 10_000.0).round(4)
        gdf_4326["keliling_m"] = perims_m.round(2)
        gdf_4326["catatan"] = "Koordinat geografis EPSG:4326"
        return gdf_4326, True

    # Mode koordinat piksel (status none / gcps / rpc)
    px_transform = Affine(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    geoms_px = [
        shape(geom_dict)
        for geom_dict, val in rasterio_shapes(mask_u8, mask=(mask_u8 > 0), transform=px_transform)
        if int(val) == 1
    ]
    if not geoms_px:
        return gpd.GeoDataFrame(columns=["id_poligon", "nama_file", "luas_px2", "geometry"]), False

    gdf_px = gpd.GeoDataFrame(
        {"id_poligon": list(range(1, len(geoms_px) + 1)), "geometry": geoms_px}
    )
    areas_px = gdf_px.geometry.area.astype(float)
    perims_px = gdf_px.geometry.length.astype(float)
    centroids_px = gdf_px.geometry.centroid

    px_sz = float(px_size_manual) if (px_size_manual is not None and float(px_size_manual) > 0) else None
    gdf_px["nama_file"] = filename
    gdf_px["status_georef"] = status
    gdf_px["simulasi"] = simulasi
    gdf_px["sistem_koordinat"] = "Koordinat Piksel (citra tidak bergeoreferensi)"
    gdf_px["centroid_x_px"] = centroids_px.x.round(2)
    gdf_px["centroid_y_px"] = centroids_px.y.round(2)
    gdf_px["luas_px2"] = areas_px.round(1)
    gdf_px["luas_ha"] = (areas_px * (px_sz * px_sz) / 10_000.0).round(4) if px_sz else None
    gdf_px["keliling_px"] = perims_px.round(2)
    gdf_px["catatan"] = "Koordinat piksel (citra tidak bergeoreferensi)"
    return gdf_px, False


def export_polygons_geojson_bytes(gdf: gpd.GeoDataFrame, is_wgs84: bool) -> bytes:
    """Ekspor poligon ke GeoJSON dengan properti dan catatan sistem koordinat yang jelas."""
    if gdf.empty:
        payload = {
            "type": "FeatureCollection",
            "features": [],
            "properties": {
                "sistem_koordinat": "EPSG:4326" if is_wgs84 else "Koordinat Piksel (tidak bergeoreferensi)"
            },
        }
        return json.dumps(payload, indent=2).encode("utf-8")

    fc = json.loads(gdf.to_json())
    fc["metadata"] = {
        "sistem_koordinat": "EPSG:4326" if is_wgs84 else "Koordinat Piksel (citra tidak bergeoreferensi)",
        "catatan": (
            "Koordinat geografis WGS84 (EPSG:4326)"
            if is_wgs84
            else "PERHATIAN: Geometri memakai indeks piksel citra karena tidak bergeoreferensi."
        ),
    }
    return json.dumps(fc, indent=2).encode("utf-8")


def export_polygons_shapefile_zip_bytes(gdf: gpd.GeoDataFrame, stem: str, is_wgs84: bool) -> bytes:
    """Ekspor poligon ke berkas Shapefile terkompresi ZIP (.shp/.dbf/.shx/.prj/.cpg)."""
    buf = io.BytesIO()
    if gdf.empty:
        return b""

    # Potong nama kolom <= 10 karakter agar sesuai standar DBF Shapefile tanpa peringatan berlebih
    rename_map = {
        "id_poligon": "id_pol",
        "nama_file": "nama_file",
        "status_georef": "st_georef",
        "crs_sumber": "crs_src",
        "simulasi": "simulasi",
        "sistem_koordinat": "sis_koord",
        "centroid_lat": "lat_pusat",
        "centroid_lon": "lon_pusat",
        "centroid_x_px": "x_px",
        "centroid_y_px": "y_px",
        "luas_m2": "luas_m2",
        "luas_ha": "luas_ha",
        "luas_px2": "luas_px2",
        "keliling_m": "keliling_m",
        "keliling_px": "kel_px",
        "catatan": "catatan",
    }
    out_gdf = gdf.rename(columns={k: v for k, v in rename_map.items() if k in gdf.columns}).copy()

    with tempfile.TemporaryDirectory() as td:
        shp_path = Path(td) / f"{stem}_poligon.shp"
        out_gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
        if not is_wgs84:
            # Sertakan catatan teks agar pengguna tahu ini koordinat piksel tanpa .prj
            (Path(td) / "CATATAN_KOORDINAT_PIKSEL.txt").write_text(
                "Berkas Shapefile ini menggunakan koordinat piksel karena citra sumber tidak bergeoreferensi.\n",
                encoding="utf-8",
            )
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(Path(td).iterdir()):
                if f.is_file():
                    zf.write(f, arcname=f.name)
    buf.seek(0)
    return buf.getvalue()


def _ring_to_kml_coords(ring_coords: Any) -> str:
    return " ".join(f"{float(pt[0]):.7f},{float(pt[1]):.7f},0" for pt in ring_coords)


def export_polygons_kml_bytes(gdf: gpd.GeoDataFrame, title: str) -> bytes:
    """Bangun KML 2.2 valid dalam EPSG:4326 untuk poligon deteksi longsor."""
    placemarks: list[str] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        poly_xml_parts: list[str] = []
        for poly in polys:
            ext = _ring_to_kml_coords(poly.exterior.coords)
            inner_xml = "".join(
                f"<innerBoundaryIs><LinearRing><coordinates>{_ring_to_kml_coords(interior.coords)}</coordinates></LinearRing></innerBoundaryIs>"
                for interior in poly.interiors
            )
            poly_xml_parts.append(
                f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{ext}</coordinates></LinearRing></outerBoundaryIs>{inner_xml}</Polygon>"
            )

        geom_xml = (
            f"<MultiGeometry>{''.join(poly_xml_parts)}</MultiGeometry>"
            if len(poly_xml_parts) > 1
            else poly_xml_parts[0]
        )
        luas_ha = row.get("luas_ha", "-")
        desc = html.escape(
            f"File: {row.get('nama_file', '-')} | Luas: {luas_ha} ha | "
            f"CRS: {row.get('crs_sumber', 'EPSG:4326')}"
        )
        name = html.escape(f"Longsor #{row.get('id_poligon', '')}")
        placemarks.append(
            f"<Placemark><name>{name}</name><description>{desc}</description>{geom_xml}</Placemark>"
        )

    kml_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>{html.escape(title)}</name>\n"
        "    <Style id=\"landslideStyle\">\n"
        "      <LineStyle><color>ff4d48e5</color><width>2</width></LineStyle>\n"
        "      <PolyStyle><color>734d48e5</color></PolyStyle>\n"
        "    </Style>\n"
        f"    {''.join(placemarks)}\n"
        "  </Document>\n"
        "</kml>\n"
    )
    return kml_text.encode("utf-8")


def export_polygons_csv_bytes(gdf: gpd.GeoDataFrame) -> bytes:
    """Ekspor tabel atribut poligon (tanpa kolom geometri) menjadi CSV UTF-8."""
    df_attr = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))
    return df_attr.to_csv(index=False).encode("utf-8-sig")
