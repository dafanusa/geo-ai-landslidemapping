"""Halaman 4: Peta Interaktif — georeferensi otomatis, layer terrain DEM, statistik zonal, dan ekspor."""

from __future__ import annotations

import hashlib
import importlib
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

import core.config as _cfg_mod
import core.geo_utils as _geo_mod
import core.terrain as _terrain_mod

# Pastikan modul helper yang ter-cache di sesi Streamlit hot-reload ikut diperbarui
if "terrain_map" not in inspect.signature(_geo_mod.build_interactive_map).parameters or "georef_overlays" not in inspect.signature(_geo_mod.build_interactive_map).parameters:
    importlib.reload(_cfg_mod)
    importlib.reload(_geo_mod)
    importlib.reload(_terrain_mod)

from core.config import (
    PALETTE,
    TERRAIN_CONTEXT_NOTE,
    get_dem_cache_dir,
    get_dem_dir,
)
from core.geo_export import extract_detection_polygons
from core.geo_utils import (
    DUPLICATE_LOCATION_WARNING,
    generate_coord_csv_template,
    get_region_geometries_and_centroids,
    load_study_areas_gdf,
    parse_coord_csv,
    build_interactive_map,
    validate_point_in_region,
)
from core.terrain import (
    SLOPE_CLASSES,
    SUSCEPTIBILITY_CLASSES,
    compute_detection_slope_overlay,
    compute_elevation_profile,
    export_terrain_geotiff_bytes,
    extract_contours_geojson,
    load_all_terrain_data,
    sample_terrain_at_point,
)
from core.ui import (
    apply_minimal_plotly_layout,
    render_disclaimer,
    render_metric_card,
    render_page_header,
)


@st.cache_data(show_spinner=False)
def _cached_contours(
    region_name: str,
    elev_grid: np.ndarray,
    transform_vals: tuple[float, ...],
    interval: float,
) -> dict[str, Any]:
    """Cache ekstraksi kontur agar perubahan opacity atau klik peta tidak menghitung ulang kontur."""
    from affine import Affine

    return extract_contours_geojson(elev_grid, Affine(*transform_vals), interval=interval)


def _collect_uploaded_records() -> list[dict[str, Any]]:
    """Kumpulkan seluruh hasil deteksi aktif dari Deteksi Tunggal dan Batch Upload."""
    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    single = st.session_state.get("single_result")
    if single is not None and single.get("mask") is not None:
        fname = str(single.get("filename", "Deteksi Tunggal"))
        records.append(
            {
                "id": f"single::{fname}",
                "filename": fname,
                "source": "Deteksi Tunggal",
                "mask": single["mask"],
                "stats": single.get("stats") or {},
                "georef": single.get("georef")
                or {
                    "status": "georeferenced"
                    if (single.get("geo_meta") or {}).get("is_georeferenced")
                    else "none",
                    "crs": (single.get("geo_meta") or {}).get("crs"),
                    "bounds_wgs84": (
                        (
                            single["geo_meta"]["bounds_wgs84"][0][1],
                            single["geo_meta"]["bounds_wgs84"][0][0],
                            single["geo_meta"]["bounds_wgs84"][1][1],
                            single["geo_meta"]["bounds_wgs84"][1][0],
                        )
                        if (single.get("geo_meta") or {}).get("bounds_wgs84")
                        else None
                    ),
                    "simulasi": False,
                    "keterangan": "Hasil deteksi tunggal.",
                },
                "orig_hw": single.get("orig_hw") or single["mask"].shape,
            }
        )
        seen_names.add(fname)

    batch_state = st.session_state.get("batch_results")
    if batch_state is not None and batch_state.get("items"):
        for idx, it in enumerate(batch_state["items"]):
            fname = str(it.get("filename", f"berkas_{idx}"))
            key_id = f"batch::{idx}::{fname}"
            if it.get("status") != "Berhasil":
                records.append(
                    {
                        "id": key_id,
                        "filename": fname,
                        "source": "Batch Upload",
                        "mask": None,
                        "stats": {},
                        "georef": it.get("georef")
                        or {"status": "invalid", "keterangan": it.get("error", "Gagal diproses.")},
                        "orig_hw": None,
                    }
                )
            else:
                records.append(
                    {
                        "id": key_id,
                        "filename": fname,
                        "source": "Batch Upload",
                        "mask": it.get("mask"),
                        "stats": it.get("stats") or {},
                        "georef": it.get("georef") or {"status": "none", "keterangan": "Tanpa koordinat."},
                        "orig_hw": it.get("orig_hw") or (it["mask"].shape if it.get("mask") is not None else None),
                    }
                )
    return records


render_page_header(
    "Peta Interaktif & Analisis Terrain",
    "Pemetaan otomatis citra bergeoreferensi dan titik EXIF GPS, dilengkapi konteks layer terrain DEM dan statistik zonal.",
    badge="Pemetaan Geospasial & Terrain",
)

# Catatan wajib mengenai peran DEM vs model U-Net
st.markdown(
    f"""
    <div class="minimal-card" style="margin-bottom:1rem;padding:12px 16px;">
        <div style="font-size:0.86rem;color:{PALETTE['navy_dark']};font-weight:500;">
            {TERRAIN_CONTEXT_NOTE}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Muat shapefile batas wilayah studi
study_gdf, shp_err = load_study_areas_gdf()
if shp_err and study_gdf is None:
    st.info(f"{shp_err} Peta tetap ditampilkan menggunakan citra satelit dasar.")
elif shp_err:
    st.warning(shp_err)

region_geoms, _ = get_region_geometries_and_centroids(study_gdf)

# Muat data terrain DEM (dari cache ringan atau GeoTIFF DEMNAS mentah)
dem_dir = get_dem_dir()
cache_dir = get_dem_cache_dir()
with st.spinner("Memeriksa dan memuat layer terrain DEM..."):
    terrain_map, terrain_source, terrain_err = load_all_terrain_data(
        dem_dir_str=str(dem_dir) if dem_dir else None,
        cache_dir_str=str(cache_dir) if cache_dir else None,
        _study_gdf=study_gdf,
    )

if terrain_err:
    st.warning(f"Sebagian layer DEM gagal diproses: {terrain_err}")

has_terrain = bool(terrain_map)
if not has_terrain:
    st.markdown(
        f"""
        <div class="minimal-card" style="margin-bottom:1rem;">
            <div class="minimal-card-title">Data DEM belum tersedia</div>
            <div class="minimal-card-body">
                Layer elevasi, hillshade, kemiringan lereng, dan profil elevasi belum dapat ditampilkan karena
                berkas DEM mentah maupun cache turunannya belum ditemukan.<br><br>
                <strong>Cara menyiapkan data DEM:</strong>
                <ol style="margin:6px 0 0 1.2rem;padding:0;">
                    <li>Unduh data DEMNAS (format GeoTIFF <code>.tif</code>, <code>EPSG:4326</code>, satuan elevasi meter) dari portal <strong>Badan Informasi Geospasial (BIG)</strong>.</li>
                    <li>Letakkan berkas <code>.tif</code> ke folder <code>Dataset Longsor/DEMNAS/</code> (atau <code>sample_data/dem/</code>).</li>
                    <li>Untuk deployment ke Streamlit Cloud, jalankan <code>python scripts/make_dem_cache.py</code> guna menghasilkan raster turunan ringan di <code>sample_data/dem_cache/</code>.</li>
                </ol>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.caption(f"Sumber layer terrain aktif: **{terrain_source}** ({', '.join(terrain_map.keys())})")

# ---------------------------------------------------------------------
# 1. Klasifikasi Berkas & Koordinat Perkiraan Opsional (Hanya untuk status 'none')
# ---------------------------------------------------------------------
all_records = _collect_uploaded_records()
none_records = [r for r in all_records if (r["georef"].get("status") == "none" and r.get("mask") is not None)]
user_none_coords: dict[str, dict[str, Any]] = st.session_state.get("user_none_coords", {})

# ---------------------------------------------------------------------
# 2. Kontrol Sidebar: Daftar File (tampil/sembunyi) & Kontrol Terrain
# ---------------------------------------------------------------------
with st.sidebar:
    st.subheader("Daftar File di Peta")
    mappable_candidates: list[dict[str, Any]] = []
    unmappable_rows: list[dict[str, str]] = []

    for rec in all_records:
        g = rec["georef"]
        st_code = str(g.get("status", "none"))
        fname = rec["filename"]
        if st_code == "georeferenced" and g.get("bounds_wgs84") and rec.get("mask") is not None:
            mappable_candidates.append({**rec, "map_kind": "georef_overlay"})
        elif st_code == "exif_gps" and g.get("center_lat") is not None:
            mappable_candidates.append({**rec, "map_kind": "exif_point"})
        elif st_code == "none" and fname in user_none_coords and rec.get("mask") is not None:
            mappable_candidates.append({**rec, "map_kind": "manual_point", "manual_coord": user_none_coords[fname]})
        else:
            reason = g.get("keterangan") or (
                "Perlu orthorektifikasi/warp terlebih dahulu." if st_code in ("gcps", "rpc") else "Tidak memiliki koordinat."
            )
            unmappable_rows.append(
                {
                    "Nama File": fname,
                    "Sumber": rec["source"],
                    "Status Georeferensi": st_code,
                    "Alasan": str(reason),
                }
            )

    visible_ids: set[str] = set()
    if not mappable_candidates:
        st.caption("Belum ada berkas bergeoreferensi atau EXIF GPS untuk ditampilkan.")
    else:
        for mc in mappable_candidates:
            kind_lbl = (
                "Bergeoreferensi"
                if mc["map_kind"] == "georef_overlay"
                else ("EXIF GPS" if mc["map_kind"] == "exif_point" else "Posisi Perkiraan")
            )
            chk = st.checkbox(
                f"{mc['filename']} ({kind_lbl})",
                value=True,
                key=f"map_vis_{mc['id']}",
            )
            if chk:
                visible_ids.add(mc["id"])

    st.markdown("---")
    st.subheader("Kontrol Peta & Terrain")
    click_modes = []
    if has_terrain:
        click_modes.extend(["Klik Titik (Inspeksi Terrain)", "Profil Elevasi (2 Titik)"])
    if none_records:
        click_modes.append("Tandai Posisi Perkiraan (File Tanpa Koordinat)")
    if not click_modes:
        click_modes = ["Klik Titik (Inspeksi Terrain)"]

    interaction_mode = st.radio(
        "Mode Klik Peta",
        options=click_modes,
        disabled=(not has_terrain and not none_records),
        help="Klik langsung pada peta sesuai mode yang dipilih.",
    )

    mark_target_file = None
    if interaction_mode == "Tandai Posisi Perkiraan (File Tanpa Koordinat)" and none_records:
        mark_target_file = st.selectbox(
            "Berkas yang ditandai saat klik peta",
            options=[r["filename"] for r in none_records],
        )

    if has_terrain:
        st.markdown("**Transparansi Layer**")
        elev_op = st.slider("Elevasi", 0.0, 1.0, 0.70, 0.05)
        hs_op = st.slider("Hillshade", 0.0, 1.0, 0.45, 0.05)
        slope_op = st.slider("Kemiringan Lereng", 0.0, 1.0, 0.65, 0.05)
        susc_op = st.slider("Zona Kerawanan", 0.0, 1.0, 0.60, 0.05)
        contour_interval = st.select_slider(
            "Interval Kontur (m)",
            options=[50, 100, 150, 200, 250],
            value=100,
        )
    else:
        elev_op, hs_op, slope_op, susc_op, contour_interval = 0.70, 0.45, 0.65, 0.60, 100

# ---------------------------------------------------------------------
# 3. Susun Overlay Bergeoreferensi & Marker Titik (EXIF / Posisi Perkiraan) + Cek Duplikat
# ---------------------------------------------------------------------
visible_mappable = [mc for mc in mappable_candidates if mc["id"] in visible_ids]
georef_overlays: list[dict[str, Any]] = []
point_markers: list[dict[str, Any]] = []

bounds_counts: dict[tuple[float, float, float, float], int] = {}
point_counts: dict[tuple[float, float], int] = {}

for mc in visible_mappable:
    g = mc["georef"]
    if mc["map_kind"] == "georef_overlay":
        bw = g["bounds_wgs84"]
        b_key = (round(bw[0], 5), round(bw[1], 5), round(bw[2], 5), round(bw[3], 5))
        bounds_counts[b_key] = bounds_counts.get(b_key, 0) + 1
    elif mc["map_kind"] == "exif_point":
        p_key = (round(float(g["center_lat"]), 6), round(float(g["center_lon"]), 6))
        point_counts[p_key] = point_counts.get(p_key, 0) + 1
    elif mc["map_kind"] == "manual_point":
        coord = mc["manual_coord"]
        p_key = (round(float(coord["lat"]), 6), round(float(coord["lon"]), 6))
        point_counts[p_key] = point_counts.get(p_key, 0) + 1

dup_warnings: list[str] = []
if any(c > 1 for c in bounds_counts.values()) or any(c > 1 for c in point_counts.values()):
    dup_warnings.append(DUPLICATE_LOCATION_WARNING)

for mc in visible_mappable:
    g = mc["georef"]
    st_d = mc["stats"]
    if mc["map_kind"] == "georef_overlay":
        bw = g["bounds_wgs84"]
        b_key = (round(bw[0], 5), round(bw[1], 5), round(bw[2], 5), round(bw[3], 5))
        dup_warn = DUPLICATE_LOCATION_WARNING if bounds_counts.get(b_key, 0) > 1 else None
        poly_gdf, is_wgs = extract_detection_polygons(mc["mask"], g, mc["filename"])
        georef_overlays.append(
            {
                "filename": mc["filename"],
                "mask": mc["mask"],
                "bounds_folium": ((bw[1], bw[0]), (bw[3], bw[2])),
                "georef": g,
                "stats": st_d,
                "polygons_gdf": poly_gdf if (is_wgs and not poly_gdf.empty) else None,
                "warning": dup_warn,
            }
        )
    elif mc["map_kind"] == "exif_point":
        lat_v, lon_v = float(g["center_lat"]), float(g["center_lon"])
        p_key = (round(lat_v, 6), round(lon_v, 6))
        warns = ["EXIF GPS hanya posisi kamera, bukan batas area piksel."]
        if point_counts.get(p_key, 0) > 1:
            warns.append(DUPLICATE_LOCATION_WARNING)
        point_markers.append(
            {
                "filename": mc["filename"],
                "lat": lat_v,
                "lon": lon_v,
                "size_str": f"{mc['orig_hw'][1]}x{mc['orig_hw'][0]}" if mc.get("orig_hw") else "-",
                "landslide_pct": st_d.get("landslide_pct", 0.0),
                "blob_count": st_d.get("blob_count", 0),
                "area_ha": st_d.get("area_ha"),
                "georef_status": "titik kamera (EXIF)",
                "crs": g.get("crs") or "EPSG:4326 (EXIF)",
                "simulasi": g.get("simulasi", False),
                "warning": " | ".join(warns),
            }
        )
    elif mc["map_kind"] == "manual_point":
        coord = mc["manual_coord"]
        lat_v, lon_v = float(coord["lat"]), float(coord["lon"])
        p_key = (round(lat_v, 6), round(lon_v, 6))
        warns: list[str] = []
        if coord.get("region_warning"):
            warns.append(coord["region_warning"])
        if point_counts.get(p_key, 0) > 1:
            warns.append(DUPLICATE_LOCATION_WARNING)
        point_markers.append(
            {
                "filename": mc["filename"],
                "lat": lat_v,
                "lon": lon_v,
                "size_str": f"{mc['orig_hw'][1]}x{mc['orig_hw'][0]}" if mc.get("orig_hw") else "-",
                "landslide_pct": st_d.get("landslide_pct", 0.0),
                "blob_count": st_d.get("blob_count", 0),
                "area_ha": st_d.get("area_ha"),
                "georef_status": "posisi perkiraan (manual/CSV)",
                "crs": "EPSG:4326 (perkiraan)",
                "simulasi": False,
                "warning": " | ".join(warns) if warns else None,
            }
        )

for dw in dup_warnings:
    st.warning(dw)

# ---------------------------------------------------------------------
# 4. Tombol Zoom Wilayah + Peta 650 px + Legenda Layer di Sebelah Peta
# ---------------------------------------------------------------------
z1, z2, z3, z4 = st.columns([1.0, 1.0, 1.0, 1.5], gap="small")
with z1:
    if st.button(
        "Zoom ke Lombok",
        type="secondary",
        width="stretch",
        disabled=(study_gdf is None and "Lombok" not in terrain_map),
    ):
        if "Lombok" in terrain_map:
            st.session_state["map_fit_bounds"] = terrain_map["Lombok"]["bounds_wgs84"]
        elif study_gdf is not None:
            sub = study_gdf[study_gdf["nama_wilayah"].str.contains("Lombok", case=False, na=False)]
            if not sub.empty:
                minx, miny, maxx, maxy = sub.total_bounds
                st.session_state["map_fit_bounds"] = ((float(miny), float(minx)), (float(maxy), float(maxx)))
with z2:
    if st.button(
        "Zoom ke Palu",
        type="secondary",
        width="stretch",
        disabled=(study_gdf is None and "Palu" not in terrain_map),
    ):
        if "Palu" in terrain_map:
            st.session_state["map_fit_bounds"] = terrain_map["Palu"]["bounds_wgs84"]
        elif study_gdf is not None:
            sub = study_gdf[study_gdf["nama_wilayah"].str.contains("Palu", case=False, na=False)]
            if not sub.empty:
                minx, miny, maxx, maxy = sub.total_bounds
                st.session_state["map_fit_bounds"] = ((float(miny), float(minx)), (float(maxy), float(maxx)))
with z3:
    if st.button("Reset Tampilan Peta", type="secondary", width="stretch"):
        st.session_state["map_fit_bounds"] = None
with z4:
    if has_terrain and interaction_mode == "Profil Elevasi (2 Titik)":
        pts = st.session_state.get("profile_pts", [])
        if st.button(f"Reset Titik Profil ({len(pts)}/2)", type="secondary", width="stretch"):
            st.session_state["profile_pts"] = []
            st.rerun()

map_col, side_col = st.columns([2.75, 1.05], gap="medium")

with side_col:
    # Kartu Legenda Layer ringkas dan sejajar rapi di sebelah peta
    legend_parts: list[str] = []
    if has_terrain:
        min_e = min(t["zonal_stats"]["elev_min_m"] for t in terrain_map.values())
        max_e = max(t["zonal_stats"]["elev_max_m"] for t in terrain_map.values())
        legend_parts.append(
            f"<div style='margin-bottom:10px;'>"
            f"<div style='font-weight:600;margin-bottom:4px;'>Elevasi ({min_e:.0f} – {max_e:.0f} m)</div>"
            f"<div style='height:9px;border-radius:4px;border:1px solid #CBD5E1;"
            f"background:linear-gradient(90deg,#2E6F40,#7FA979,#E9E2C8,#A67C52,#6F4E37,#FFFFFF);'></div>"
            f"</div>"
        )
        slope_items = "".join(
            f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:2px;'>"
            f"<span style='width:11px;height:11px;border-radius:3px;background:{col};border:1px solid #94A3B8;flex-shrink:0;'></span>"
            f"<span>{lbl} ({desc})</span></div>"
            for _, _, lbl, col, desc in SLOPE_CLASSES
        )
        legend_parts.append(
            f"<div style='margin-bottom:10px;'>"
            f"<div style='font-weight:600;margin-bottom:4px;'>Kelas Kemiringan Lereng</div>{slope_items}</div>"
        )
        susc_items = "".join(
            f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:2px;'>"
            f"<span style='width:11px;height:11px;border-radius:3px;background:{col};border:1px solid #94A3B8;flex-shrink:0;'></span>"
            f"<span>{lbl}</span></div>"
            for _, _, lbl, col in SUSCEPTIBILITY_CLASSES
        )
        legend_parts.append(
            f"<div style='margin-bottom:10px;'>"
            f"<div style='font-weight:600;margin-bottom:4px;'>Zona Kerawanan (Lereng)</div>{susc_items}"
            f"<div style='font-size:0.71rem;color:{PALETTE['warning_text']};background:{PALETTE['warning_bg']};"
            f"padding:4px 6px;border-radius:4px;border:1px solid {PALETTE['warning_border']};margin-top:4px;line-height:1.35;'>"
            f"Indikatif, hanya berdasarkan kemiringan lereng, bukan model kerawanan longsor lengkap."
            f"</div></div>"
        )

    legend_parts.append(
        f"<div style='padding-top:6px;border-top:1px solid {PALETTE['border']};'>"
        f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:3px;'>"
        f"<span style='width:11px;height:11px;border-radius:3px;background:#60A5FA;display:inline-block;'></span>"
        f"<span>Batas Wilayah Studi</span></div>"
        f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:3px;'>"
        f"<span style='width:11px;height:11px;border-radius:3px;background:{PALETTE['landslide']};opacity:0.65;display:inline-block;'></span>"
        f"<span>Deteksi U-Net (Bergeoreferensi)</span></div>"
        f"<div style='display:flex;align-items:center;gap:6px;'>"
        f"<span style='width:11px;height:11px;border-radius:999px;background:#2563EB;display:inline-block;'></span>"
        f"<span>Titik Kamera (EXIF) / Perkiraan</span></div>"
        f"</div>"
    )

    st.markdown(
        f"""
        <div class="minimal-metric-card" style="padding:14px 15px;margin-bottom:0.75rem;">
            <div style="font-size:0.86rem;font-weight:700;color:{PALETTE['navy_dark']};margin-bottom:8px;">
                Legenda Layer
            </div>
            <div style="font-size:0.77rem;color:{PALETTE['text_primary']};line-height:1.45;">
                {''.join(legend_parts)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if has_terrain and interaction_mode == "Klik Titik (Inspeksi Terrain)":
        clicked_pt = st.session_state.get("terrain_clicked_pt")
        if clicked_pt is None:
            st.markdown(
                f"""
                <div class="minimal-card" style="padding:12px 14px;height:auto;">
                    <div style="font-size:0.82rem;font-weight:600;color:{PALETTE['navy_dark']};">
                        Inspeksi Titik
                    </div>
                    <div style="font-size:0.77rem;color:{PALETTE['text_secondary']};margin-top:4px;">
                        Klik titik di peta untuk membaca elevasi, slope, aspect, dan kelas lereng.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            info = sample_terrain_at_point(clicked_pt[0], clicked_pt[1], terrain_map, study_gdf)
            if not info["valid"]:
                st.warning(f"({clicked_pt[0]:.5f}, {clicked_pt[1]:.5f}): {info['message']}")
            else:
                st.markdown(
                    f"""
                    <div class="minimal-card" style="padding:12px 14px;height:auto;">
                        <div style="font-size:0.82rem;font-weight:600;color:{PALETTE['navy_dark']};">
                            Inspeksi Titik ({info['region']})
                        </div>
                        <div style="font-size:0.74rem;color:{PALETTE['text_secondary']};">
                            ({info['lat']:.5f}, {info['lon']:.5f})
                        </div>
                        <div style="margin-top:6px;font-size:0.80rem;line-height:1.55;">
                            Elevasi: <strong>{info['elev_m']:.1f} m</strong><br>
                            Kemiringan: <strong>{info['slope_deg']:.2f}°</strong><br>
                            Aspect: <strong>{info['compass']}</strong>{f" ({info['aspect_deg']:.0f}°)" if info['aspect_deg'] is not None else ""}<br>
                            Kelas: <strong>{info['slope_class']}</strong><br>
                            Kerawanan: <strong>{info['susceptibility']}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    elif interaction_mode == "Tandai Posisi Perkiraan (File Tanpa Koordinat)" and mark_target_file:
        st.markdown(
            f"""
            <div class="minimal-card" style="padding:12px 14px;height:auto;">
                <div style="font-size:0.82rem;font-weight:600;color:{PALETTE['navy_dark']};">
                    Mode Penandaan Lokasi
                </div>
                <div style="font-size:0.77rem;color:{PALETTE['text_secondary']};margin-top:4px;">
                    Klik di peta untuk menandai posisi perkiraan berkas <strong>{mark_target_file}</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

contours_by_region: dict[str, dict[str, Any]] = {}
if has_terrain:
    for reg, tdata in terrain_map.items():
        t = tdata["transform"]
        contours_by_region[reg] = _cached_contours(
            reg, tdata["elev_4326"], (t.a, t.b, t.c, t.d, t.e, t.f), float(contour_interval)
        )

with map_col:
    fmap = build_interactive_map(
        study_gdf=study_gdf,
        georef_overlays=georef_overlays if georef_overlays else None,
        batch_markers=point_markers if point_markers else None,
        terrain_map=terrain_map if has_terrain else None,
        terrain_opacities={
            "elevasi": elev_op,
            "hillshade": hs_op,
            "slope": slope_op,
            "kerawanan": susc_op,
        },
        contours_by_region=contours_by_region if has_terrain else None,
        clicked_point=(
            st.session_state.get("terrain_clicked_pt")
            if (has_terrain and interaction_mode == "Klik Titik (Inspeksi Terrain)")
            else None
        ),
        profile_points=(
            st.session_state.get("profile_pts")
            if (has_terrain and interaction_mode == "Profil Elevasi (2 Titik)")
            else None
        ),
        fit_bounds_override=st.session_state.get("map_fit_bounds"),
    )

    need_clicks = has_terrain or (interaction_mode == "Tandai Posisi Perkiraan (File Tanpa Koordinat)")
    map_state = st_folium(
        fmap,
        height=650,
        use_container_width=True,
        returned_objects=["last_clicked"] if need_clicks else [],
        key="interactive_terrain_map",
    )

# Proses event klik peta
if need_clicks and isinstance(map_state, dict) and map_state.get("last_clicked"):
    lc = map_state["last_clicked"]
    click_lat = lc.get("lat")
    click_lng = lc.get("lng")
    if click_lat is not None and click_lng is not None:
        click_sig = f"{interaction_mode}::{mark_target_file}::{float(click_lat):.6f},{float(click_lng):.6f}"
        if st.session_state.get("last_processed_click") != click_sig:
            st.session_state["last_processed_click"] = click_sig
            pt = (float(click_lat), float(click_lng))
            if interaction_mode == "Klik Titik (Inspeksi Terrain)":
                st.session_state["terrain_clicked_pt"] = pt
            elif interaction_mode == "Profil Elevasi (2 Titik)":
                pts = list(st.session_state.get("profile_pts", []))
                pts = [pt] if len(pts) >= 2 else (pts + [pt])
                st.session_state["profile_pts"] = pts
            elif interaction_mode == "Tandai Posisi Perkiraan (File Tanpa Koordinat)" and mark_target_file:
                reg_warn = validate_point_in_region(mark_target_file, pt[0], pt[1], region_geoms)
                user_none_coords[mark_target_file] = {
                    "lat": pt[0],
                    "lon": pt[1],
                    "region_warning": reg_warn,
                }
                st.session_state["user_none_coords"] = user_none_coords
            st.rerun()

st.caption(
    "Basemap menggunakan Citra Satelit (Esri World Imagery). Peta hanya menampilkan overlay bergeoreferensi "
    "dan penanda titik EXIF GPS / posisi perkiraan yang ditandai pengguna."
)

# ---------------------------------------------------------------------
# 5. Tabel Berkas "Tidak dapat dipetakan" + Opsi CSV/Hapus untuk Status 'none'
# ---------------------------------------------------------------------
if unmappable_rows:
    st.subheader("Tidak dapat dipetakan")
    st.dataframe(pd.DataFrame(unmappable_rows), width="stretch", hide_index=True)

if none_records:
    with st.expander(
        f"Opsional: Unggah CSV Koordinat Perkiraan untuk {len(none_records)} Berkas Tanpa Koordinat",
        expanded=False,
    ):
        st.caption(
            "Berkas berstatus 'Tanpa koordinat' tidak memiliki lokasi bawaan. Anda dapat mengunggah CSV "
            "(kolom: nama_file, lat, lon) atau menggunakan mode klik peta 'Tandai Posisi Perkiraan' di sidebar. "
            "Semua koordinat yang ditambahkan akan diberi label 'posisi perkiraan' dan divalidasi terhadap poligon wilayah studi."
        )
        c_dl, c_up, c_clr = st.columns([1.2, 2.0, 0.9], gap="medium")
        with c_dl:
            tpl = generate_coord_csv_template([r["filename"] for r in none_records])
            st.download_button(
                "Unduh Template CSV",
                data=tpl,
                file_name="template_koordinat_perkiraan.csv",
                mime="text/csv",
                type="secondary",
                width="stretch",
            )
        with c_up:
            up_csv = st.file_uploader(
                "Unggah CSV (nama_file, lat, lon)",
                type=["csv"],
                key="none_coord_csv_uploader",
            )
            if up_csv is not None:
                c_bytes = up_csv.getvalue()
                c_sig = hashlib.sha256(c_bytes).hexdigest()
                if st.session_state.get("last_none_csv_sig") != c_sig:
                    try:
                        mapping, warns = parse_coord_csv(c_bytes)
                        matched_n = 0
                        for rec in none_records:
                            fn = rec["filename"]
                            k1 = Path(fn).name.lower()
                            k2 = Path(fn).stem.lower()
                            coords = mapping.get(k1) or mapping.get(k2)
                            if coords is not None:
                                r_warn = validate_point_in_region(fn, coords[0], coords[1], region_geoms)
                                user_none_coords[fn] = {
                                    "lat": coords[0],
                                    "lon": coords[1],
                                    "region_warning": r_warn,
                                }
                                matched_n += 1
                        st.session_state["user_none_coords"] = user_none_coords
                        st.session_state["last_none_csv_sig"] = c_sig
                        if matched_n > 0:
                            st.success(f"Menerapkan posisi perkiraan ke {matched_n} berkas.")
                            for w in warns:
                                st.warning(w)
                            st.rerun()
                        else:
                            st.warning("Tidak ada nama_file di CSV yang cocok dengan berkas tanpa koordinat.")
                    except ValueError as err:
                        st.error(str(err))
        with c_clr:
            if user_none_coords and st.button("Hapus Penanda Perkiraan", type="secondary", width="stretch"):
                st.session_state["user_none_coords"] = {}
                st.session_state.pop("last_none_csv_sig", None)
                st.rerun()

# ---------------------------------------------------------------------
# 6. Grafik Profil Elevasi (saat mode 2 titik aktif & 2 titik terpilih)
# ---------------------------------------------------------------------
if has_terrain and interaction_mode == "Profil Elevasi (2 Titik)":
    pts = st.session_state.get("profile_pts", [])
    if len(pts) == 2:
        st.subheader("Profil Elevasi Sepanjang Garis Transek")
        prof = compute_elevation_profile(pts[0][0], pts[0][1], pts[1][0], pts[1][1], terrain_map)
        if not prof["valid"]:
            st.warning(prof["message"])
        else:
            dist_m = prof["distances_m"]
            elev_m = prof["elevations_m"]
            valid_e = elev_m[np.isfinite(elev_m)]
            p1, p2, p3 = st.columns(3, gap="medium")
            with p1:
                render_metric_card("Jarak Transek", f"{prof['total_dist_m']:,.0f} m")
            with p2:
                render_metric_card("Elevasi Min / Maks", f"{np.min(valid_e):.0f} – {np.max(valid_e):.0f} m")
            with p3:
                render_metric_card("Rentang Ketinggian", f"{np.max(valid_e) - np.min(valid_e):.1f} m")

            fig_prof = go.Figure(
                data=[
                    go.Scatter(
                        x=dist_m,
                        y=elev_m,
                        mode="lines",
                        fill="tozeroy",
                        line=dict(color=str(PALETTE["accent"]), width=2.4),
                        fillcolor="rgba(30, 58, 138, 0.14)",
                        name="Elevasi (m)",
                    )
                ]
            )
            apply_minimal_plotly_layout(
                fig_prof,
                title="Profil Elevasi (Titik A ke Titik B)",
                xaxis_title="Jarak (meter)",
                yaxis_title="Elevasi (meter)",
            )
            fig_prof.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_prof, width="stretch")

# ---------------------------------------------------------------------
# 7. Statistik Zonal per Wilayah & Overlay Deteksi Bergeoreferensi vs Kelas Lereng
# ---------------------------------------------------------------------
if has_terrain:
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.subheader("Statistik Zonal Terrain per Wilayah")

    zonal_export_rows: list[dict[str, Any]] = []
    for reg, tdata in terrain_map.items():
        zs = tdata["zonal_stats"]
        st.markdown(f"#### Wilayah {reg} (CRS Metrik: `{zs['utm_crs']}`)")
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            render_metric_card(
                "Luas Wilayah DEM",
                f"{zs['luas_total_km2']:,.2f} km²",
                subtitle=f"Resolusi ~{zs['resolusi_m']:.1f} m",
            )
        with c2:
            render_metric_card(
                "Elevasi (Min / Maks)",
                f"{zs['elev_min_m']:.0f} – {zs['elev_max_m']:.0f} m",
                subtitle=f"Rata-rata: {zs['elev_mean_m']:.1f} m",
            )
        with c3:
            render_metric_card("Rata-rata Lereng", f"{zs['slope_mean_deg']:.2f}°")
        with c4:
            render_metric_card("Lereng Maksimum", f"{zs['slope_max_deg']:.2f}°")

        cls_df = pd.DataFrame(zs["kelas_lereng"])
        for _, cr in cls_df.iterrows():
            zonal_export_rows.append(
                {
                    "Wilayah": reg,
                    "CRS Metrik": zs["utm_crs"],
                    "Luas Total (km2)": round(zs["luas_total_km2"], 3),
                    "Elevasi Min (m)": round(zs["elev_min_m"], 2),
                    "Elevasi Rata-rata (m)": round(zs["elev_mean_m"], 2),
                    "Elevasi Maks (m)": round(zs["elev_max_m"], 2),
                    "Slope Rata-rata (deg)": round(zs["slope_mean_deg"], 2),
                    "Slope Maks (deg)": round(zs["slope_max_deg"], 2),
                    "Kelas Lereng": f"{cr['kelas']} ({cr['keterangan']})",
                    "Persentase (%)": round(cr["persen"], 2),
                    "Luas Kelas (km2)": round(cr["luas_km2"], 3),
                }
            )

        tbl_col, chart_col = st.columns([1.0, 1.3], gap="medium")
        with tbl_col:
            show_cls = cls_df[["kelas", "keterangan", "persen", "luas_km2"]].rename(
                columns={"kelas": "Kelas", "keterangan": "Kategori", "persen": "Persen (%)", "luas_km2": "Luas (km²)"}
            )
            show_cls["Persen (%)"] = show_cls["Persen (%)"].map(lambda v: round(float(v), 2))
            show_cls["Luas (km²)"] = show_cls["Luas (km²)"].map(lambda v: round(float(v), 2))
            st.dataframe(show_cls, width="stretch", hide_index=True)

        with chart_col:
            fig_cls = go.Figure(
                data=[
                    go.Bar(
                        x=cls_df["kelas"],
                        y=cls_df["persen"],
                        marker_color=str(PALETTE["accent"]),
                        text=[f"{v:.1f}%" for v in cls_df["persen"]],
                        textposition="outside",
                    )
                ]
            )
            apply_minimal_plotly_layout(
                fig_cls,
                title=f"Distribusi Kelas Lereng — {reg}",
                xaxis_title="Kelas Kemiringan Lereng",
                yaxis_title="Persentase Luas (%)",
            )
            fig_cls.update_layout(height=280, showlegend=False)
            st.plotly_chart(fig_cls, width="stretch")

    # Overlay spasial hasil deteksi bergeoreferensi vs kelas lereng
    st.subheader("Overlay Spasial Hasil Deteksi terhadap Kelas Lereng")
    if georef_overlays:
        first_ov = georef_overlays[0]
        ov_df, ov_msg = compute_detection_slope_overlay(
            first_ov["mask"], first_ov["bounds_folium"], terrain_map
        )
        if ov_df is None:
            st.info(ov_msg or "Overlay kelas lereng tidak dapat dihitung.")
        else:
            st.caption(f"Berkas: **{first_ov['filename']}** — {ov_msg}")
            ov_c1, ov_c2 = st.columns([1.0, 1.3], gap="medium")
            with ov_c1:
                st.dataframe(
                    ov_df[["Kelas Lereng", "Piksel Terdampak", "Persentase (%)"]],
                    width="stretch",
                    hide_index=True,
                )
            with ov_c2:
                fig_ov = go.Figure(
                    data=[
                        go.Bar(
                            x=ov_df["Kelas Lereng"],
                            y=ov_df["Persentase (%)"],
                            marker_color=str(PALETTE["landslide"]),
                            text=[f"{v:.1f}%" for v in ov_df["Persentase (%)"]],
                            textposition="outside",
                        )
                    ]
                )
                apply_minimal_plotly_layout(
                    fig_ov,
                    title="Proporsi Area Longsor Terdeteksi per Kelas Lereng",
                    xaxis_title="Kelas Lereng",
                    yaxis_title="Persentase Area Longsor (%)",
                )
                fig_ov.update_layout(height=280, showlegend=False)
                st.plotly_chart(fig_ov, width="stretch")
    else:
        st.info(
            "Bagian overlay deteksi terhadap kelas lereng disembunyikan karena belum ada hasil deteksi "
            "dari citra bergeoreferensi aktif di peta."
        )

    if zonal_export_rows:
        zonal_csv = pd.DataFrame(zonal_export_rows).to_csv(index=False).encode("utf-8-sig")
        dl_c1, dl_c2 = st.columns([1.2, 2.0], gap="medium")
        with dl_c1:
            st.download_button(
                "Unduh CSV Statistik Zonal",
                data=zonal_csv,
                file_name="statistik_zonal_terrain.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        with dl_c2:
            with st.expander("Unduh GeoTIFF Slope / Hillshade (Opsional)", expanded=False):
                for reg, tdata in terrain_map.items():
                    g1, g2 = st.columns(2)
                    with g1:
                        st.download_button(
                            f"GeoTIFF Slope ({reg})",
                            data=export_terrain_geotiff_bytes(tdata["slope_4326"], tdata["transform"]),
                            file_name=f"{reg.lower()}_slope_4326.tif",
                            mime="image/tiff",
                            type="secondary",
                            width="stretch",
                        )
                    with g2:
                        st.download_button(
                            f"GeoTIFF Hillshade ({reg})",
                            data=export_terrain_geotiff_bytes(tdata["hillshade_4326"], tdata["transform"]),
                            file_name=f"{reg.lower()}_hillshade_4326.tif",
                            mime="image/tiff",
                            type="secondary",
                            width="stretch",
                        )

render_disclaimer(include_other_region_warning=False)
