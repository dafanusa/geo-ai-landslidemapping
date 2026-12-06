import requests

url = "https://tiles.arcgis.com/tiles/DO4gTjwJVIJ7O9Ca/arcgis/rest/services/Digital_Globe_Palu_Indonesia_Oct_2/MapServer"

session = requests.Session()

try:
    response = session.get(
        url,
        params={"f": "json"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60
    )

    response.raise_for_status()
    meta = response.json()

    print("Berhasil mengambil metadata!")
    print("Nama layanan:", meta.get("mapName"))
    print("Layers:", meta.get("layers"))
    print("Spatial Reference:", meta.get("spatialReference"))

except Exception as e:
    print("Error:", e)

    print("\n=== TILE INFORMATION ===")
print(meta.get("tileInfo"))

print("\n=== FULL EXTENT ===")
print(meta.get("fullExtent"))

print("\n=== INITIAL EXTENT ===")
print(meta.get("initialExtent"))

print("\n=== COPYRIGHT ===")
print(meta.get("copyrightText"))


import math

# Mengambil metadata tile
tile_info = meta["tileInfo"]
origin = tile_info["origin"]

# Pilih level zoom
LEVEL = 17

# Mengambil resolusi berdasarkan level
lod = next(
    item for item in tile_info["lods"]
    if item["level"] == LEVEL
)

resolution = lod["resolution"]

# Mengambil batas wilayah
extent = meta["fullExtent"]

# Menghitung indeks kolom
col_min = math.floor(
    (extent["xmin"] - origin["x"]) /
    (256 * resolution)
)

col_max = math.floor(
    (extent["xmax"] - origin["x"]) /
    (256 * resolution)
)

# Menghitung indeks baris
row_min = math.floor(
    (origin["y"] - extent["ymax"]) /
    (256 * resolution)
)

row_max = math.floor(
    (origin["y"] - extent["ymin"]) /
    (256 * resolution)
)

print("Level:", LEVEL)
print("Resolution:", resolution)
print("Column:", col_min, "-", col_max)
print("Row:", row_min, "-", row_max)

total_tiles = (
    (col_max - col_min + 1) *
    (row_max - row_min + 1)
)

print("Total estimasi tile:", total_tiles)