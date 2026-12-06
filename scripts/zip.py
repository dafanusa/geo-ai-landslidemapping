"""Unduh mosaik citra satelit bergeoreferensi asli (DigitalGlobe Palu) dari ArcGIS MapServer."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer

BASE = (
    "https://tiles.arcgis.com/tiles/DO4gTjwJVIJ7O9Ca/arcgis/rest/services/"
    "Digital_Globe_Palu_Indonesia_Oct_2/MapServer"
)

# Area unduhan default di wilayah Palu (berada di dalam fullExtent layanan dan Palu.shp)
DEFAULT_LON_MIN = 119.85
DEFAULT_LAT_MIN = -0.92
DEFAULT_LON_MAX = 119.88
DEFAULT_LAT_MAX = -0.89
DEFAULT_LEVEL = 17        # Resolusi ~1.194 m/piksel (sebanding dengan data latih CAS)
MAX_TILES = 400           # Pengaman agar tidak membebani server


def download_georef_palu(
    lon_min: float = DEFAULT_LON_MIN,
    lat_min: float = DEFAULT_LAT_MIN,
    lon_max: float = DEFAULT_LON_MAX,
    lat_max: float = DEFAULT_LAT_MAX,
    level: int | None = DEFAULT_LEVEL,
    out_dir: Path = Path("citra_asli_palu"),
    tile_crop_px: int = 512,
) -> tuple[Path, list[Path]]:
    """Unduh tile ArcGIS MapServer, susun menjadi GeoTIFF EPSG:3857, dan potong patch 512x512."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mosaic_path = out_dir / "palu_asli_georef.tif"
    patches_dir = out_dir / "tiles_512"
    patches_dir.mkdir(parents=True, exist_ok=True)

    # 1) Baca metadata layanan
    resp_meta = __import__("requests").get(
        BASE, params={"f": "json"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=30
    )
    resp_meta.raise_for_status()
    meta = resp_meta.json()

    ti = meta["tileInfo"]
    tw, th = int(ti["cols"]), int(ti["rows"])
    ox, oy = float(ti["origin"]["x"]), float(ti["origin"]["y"])
    sr = ti["spatialReference"]
    wkid = int(sr.get("latestWkid") or sr["wkid"])
    if wkid == 102100:
        wkid = 3857

    lods = ti["lods"]
    lod = lods[-1] if level is None else next(l for l in lods if int(l["level"]) == int(level))
    lvl, res = int(lod["level"]), float(lod["resolution"])
    print(f"CRS: EPSG:{wkid} | level: {lvl} | resolusi: {res:.4f} m/px | format: {ti.get('format')}")

    # 2) Hitung rentang kolom & baris tile pada level terpilih
    tr = Transformer.from_crs(4326, wkid, always_xy=True)
    x0, y0 = tr.transform(lon_min, lat_max)
    x1, y1 = tr.transform(lon_max, lat_min)
    col0, col1 = int((x0 - ox) // (tw * res)), int((x1 - ox) // (tw * res))
    row0, row1 = int((oy - y0) // (th * res)), int((oy - y1) // (th * res))
    n = (col1 - col0 + 1) * (row1 - row0 + 1)
    print(f"Jumlah tile yang diunduh: {n} (kolom {col0}..{col1}, baris {row0}..{row1})")
    if n > MAX_TILES:
        raise SystemExit(
            f"Terlalu banyak tile ({n} > {MAX_TILES}). Perkecil area atau turunkan level zoom."
        )

    # 3) Unduh dan susun mosaik (dengan retry otomatis bila koneksi CDN terputus sementara)
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    retries = Retry(total=5, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retries))

    width_px = (col1 - col0 + 1) * tw
    height_px = (row1 - row0 + 1) * th
    mosaic = Image.new("RGB", (width_px, height_px))
    ok = 0

    for r in range(row0, row1 + 1):
        for c in range(col0, col1 + 1):
            resp = None
            for attempt in range(3):
                try:
                    resp = session.get(f"{BASE}/tile/{lvl}/{r}/{c}", timeout=30)
                    break
                except requests.RequestException:
                    time.sleep(0.5 * (attempt + 1))
            time.sleep(0.05)
            if resp is None or resp.status_code != 200 or not resp.content:
                continue
            try:
                im = Image.open(BytesIO(resp.content)).convert("RGB")
            except Exception:
                continue
            mosaic.paste(im, ((c - col0) * tw, (r - row0) * th))
            ok += 1

    print(f"Tile berhasil diunduh: {ok} dari {n}")
    if ok == 0:
        raise RuntimeError("Tidak ada tile yang berhasil diunduh dari server.")

    # 4) Simpan mosaik penuh sebagai GeoTIFF terkompresi (tanpa tag simulasi — koordinat asli)
    left = ox + col0 * tw * res
    top = oy - row0 * th * res
    arr_rgb = np.array(mosaic, dtype=np.uint8)
    arr_chw = np.moveaxis(arr_rgb, 2, 0)

    with rasterio.open(
        mosaic_path,
        "w",
        driver="GTiff",
        height=height_px,
        width=width_px,
        count=3,
        dtype="uint8",
        crs=f"EPSG:{wkid}",
        transform=from_origin(left, top, res, res),
        compress="deflate",
    ) as dst:
        dst.write(arr_chw)
        dst.update_tags(SOURCE="Digital_Globe_Palu_Indonesia_Oct_2", ZOOM_LEVEL=str(lvl))

    size_mb = mosaic_path.stat().st_size / (1024 * 1024)
    print(f"Mosaik tersimpan: {mosaic_path} ({width_px}x{height_px} px, {size_mb:.2f} MB)")

    # 5) Potong menjadi patch GeoTIFF 512x512 siap uji di Deteksi Tunggal / Batch Upload
    patch_paths: list[Path] = []
    if tile_crop_px > 0:
        for r_off in range(0, height_px - tile_crop_px + 1, tile_crop_px):
            for c_off in range(0, width_px - tile_crop_px + 1, tile_crop_px):
                patch = arr_chw[:, r_off : r_off + tile_crop_px, c_off : c_off + tile_crop_px]
                # Lewati petak kosong/hitam seluruhnya
                if int(patch.max()) == 0:
                    continue
                p_left = left + c_off * res
                p_top = top - r_off * res
                p_name = f"palu_asli_r{r_off // tile_crop_px:02d}_c{c_off // tile_crop_px:02d}.tif"
                p_out = patches_dir / p_name
                with rasterio.open(
                    p_out,
                    "w",
                    driver="GTiff",
                    height=tile_crop_px,
                    width=tile_crop_px,
                    count=3,
                    dtype="uint8",
                    crs=f"EPSG:{wkid}",
                    transform=from_origin(p_left, p_top, res, res),
                    compress="deflate",
                ) as dst:
                    dst.write(patch)
                    dst.update_tags(SOURCE="Digital_Globe_Palu_Indonesia_Oct_2", ZOOM_LEVEL=str(lvl))
                patch_paths.append(p_out)
        print(f"Patch {tile_crop_px}x{tile_crop_px} tersimpan: {len(patch_paths)} berkas di '{patches_dir}'")

    return mosaic_path, patch_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh citra satelit bergeoreferensi asli wilayah Palu.")
    parser.add_argument("--lon-min", type=float, default=DEFAULT_LON_MIN)
    parser.add_argument("--lat-min", type=float, default=DEFAULT_LAT_MIN)
    parser.add_argument("--lon-max", type=float, default=DEFAULT_LON_MAX)
    parser.add_argument("--lat-max", type=float, default=DEFAULT_LAT_MAX)
    parser.add_argument("--level", type=int, default=DEFAULT_LEVEL)
    parser.add_argument("--out-dir", type=Path, default=Path("citra_asli_palu"))
    parser.add_argument("--patch-size", type=int, default=512)
    args = parser.parse_args()

    download_georef_palu(
        lon_min=args.lon_min,
        lat_min=args.lat_min,
        lon_max=args.lon_max,
        lat_max=args.lat_max,
        level=args.level,
        out_dir=args.out_dir,
        tile_crop_px=args.patch_size,
    )


if __name__ == "__main__":
    main()
