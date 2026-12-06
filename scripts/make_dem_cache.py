"""Skrip pembuat cache raster terrain ringan (PNG + metadata JSON + NPZ terkompresi) dari DEMNAS mentah."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Pastikan root proyek berada di sys.path saat dijalankan sebagai skrip mandiri
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import get_dem_dir, get_shapefile_dir  # noqa: E402
from core.geo_utils import load_study_areas_gdf  # noqa: E402
from core.terrain import (  # noqa: E402
    discover_dem_files_by_region,
    process_region_dem,
    save_region_cache,
)


def build_dem_cache(
    output_dir: Path | None = None,
    max_display_px: int = 1200,
    clean: bool = True,
) -> None:
    """Proses DEMNAS mentah per wilayah dan simpan produk turunan ringan ke sample_data/dem_cache/."""
    dem_dir = get_dem_dir()
    if dem_dir is None:
        raise FileNotFoundError(
            "Folder DEM mentah ('Dataset Longsor/DEMNAS/' atau 'sample_data/dem/') tidak ditemukan. "
            "Letakkan file GeoTIFF DEMNAS BIG terlebih dahulu sebelum menjalankan skrip ini."
        )

    shp_dir = get_shapefile_dir()
    study_gdf, shp_err = load_study_areas_gdf(str(shp_dir) if shp_dir else None)
    if study_gdf is None or study_gdf.empty:
        raise FileNotFoundError(
            f"Shapefile wilayah studi tidak dapat dimuat ({shp_err or 'folder tidak ditemukan'})."
        )

    mapping = discover_dem_files_by_region(dem_dir, study_gdf)
    out_root = output_dir or (ROOT_DIR / "sample_data" / "dem_cache")
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    processed = 0
    for region, tif_paths in mapping.items():
        if not tif_paths:
            print(f"[{region}] Tidak ada file DEM yang bertumpang-tindih dengan poligon wilayah.")
            continue

        print(f"[{region}] Memproses {len(tif_paths)} berkas DEM: {[p.name for p in tif_paths]}")
        sub_gdf = study_gdf[study_gdf["nama_wilayah"].astype(str).str.contains(region, case=False, na=False)]
        tdata = process_region_dem(region, tif_paths, sub_gdf, max_display_px=max_display_px)
        saved_dir = save_region_cache(tdata, out_root)

        total_mb = sum(f.stat().st_size for f in saved_dir.iterdir() if f.is_file()) / (1024 * 1024)
        print(f"[{region}] Cache tersimpan di {saved_dir} (total ukuran: {total_mb:.2f} MB)")
        processed += 1

    if processed == 0:
        print("Peringatan: Tidak ada wilayah yang berhasil diproses dari folder DEM.")
    else:
        print(f"Selesai! {processed} wilayah berhasil di-cache ke '{out_root}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Buat cache terrain ringan (PNG + metadata JSON + NPZ) untuk deployment Streamlit Cloud."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "sample_data" / "dem_cache",
        help="Direktori output cache (default: sample_data/dem_cache).",
    )
    parser.add_argument(
        "--max-px",
        type=int,
        default=1200,
        help="Batas sisi terpanjang raster tampilan dalam piksel (default: 1200).",
    )
    parser.add_argument("--no-clean", action="store_true", help="Jangan hapus isi folder cache sebelumnya.")
    args = parser.parse_args()

    build_dem_cache(output_dir=args.out, max_display_px=args.max_px, clean=not args.no_clean)


if __name__ == "__main__":
    main()
