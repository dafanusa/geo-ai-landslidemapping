import random, glob, os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

# ===== PENGATURAN =====
WILAYAH = "Palu"                      # "Palu" atau "Lombok"
SHP = r"Dataset Longsor\study areas shp\Palu.shp"   # Lombok: Lombokt.shp
IMG_DIR = r"Dataset Longsor\palu\img"
FILES = sorted(glob.glob(IMG_DIR + r"\*.tif"))[:5]  # ganti dengan daftar file data test abang
PIXEL_SIZE_M = 3.0                    # ASUMSI, ganti jika resolusi asli diketahui
OUT_DIR = "demo_georef"
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED)

# ===== Poligon wilayah studi =====
gdf = gpd.read_file(SHP)
if gdf.crs is None:
    gdf = gdf.set_crs(4326)           # sesuaikan jika .prj menunjukkan CRS lain
utm = gdf.estimate_utm_crs()          # zona UTM otomatis
poly = gdf.to_crs(utm).unary_union

def titik_acak_dalam(poly, margin_m):
    minx, miny, maxx, maxy = poly.bounds
    while True:
        p = Point(random.uniform(minx, maxx), random.uniform(miny, maxy))
        if poly.buffer(-margin_m).contains(p):   # tile tidak keluar dari poligon
            return p

rows = []
for f in FILES:
    with rasterio.open(f) as src:
        data = src.read()
        h, w = src.height, src.width
        sisi_m = max(h, w) * PIXEL_SIZE_M
        p = titik_acak_dalam(poly, sisi_m)

        # sudut kiri-atas tile, titik acak jadi pusat tile
        x0 = p.x - (w * PIXEL_SIZE_M) / 2
        y0 = p.y + (h * PIXEL_SIZE_M) / 2
        profile = src.profile.copy()
        profile.update(
            crs=utm, transform=from_origin(x0, y0, PIXEL_SIZE_M, PIXEL_SIZE_M),
        )
        out = os.path.join(OUT_DIR, os.path.basename(f))
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(GEOREFERENCE="SIMULATED_FOR_DEMO",
                            NOTE="Lokasi acak dalam study area, bukan lokasi asli")

    ll = gpd.GeoSeries([p], crs=utm).to_crs(4326).iloc[0]
    rows.append({"nama_file": os.path.basename(f), "lat": ll.y, "lon": ll.x,
                 "wilayah": WILAYAH, "keterangan": "simulasi"})

import pandas as pd
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "koordinat_demo.csv"), index=False)
print(pd.DataFrame(rows))