"""Skrip utilitas untuk membuat subset kecil dataset (sample_data/) dari split test notebook."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

# Pastikan root proyek berada di sys.path saat dijalankan sebagai skrip mandiri
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import (  # noqa: E402
    DATASET_REGIONS,
    find_child_ci,
    get_dataset_dir,
    get_region_dirs,
    get_shapefile_dir,
    is_image_file,
)


def _compute_notebook_test_split(dataset_dir: Path) -> pd.DataFrame:
    """Replikasi split 70/15/15 (random_state=42) sesuai Longsor_ML_FIXXX.ipynb."""
    records: list[dict[str, object]] = []
    for region in DATASET_REGIONS:
        dirs = get_region_dirs(dataset_dir, region)
        img_dir = dirs["img"]
        mask_dir = dirs["mask"]
        if img_dir is None or mask_dir is None:
            continue
        region_folder = dirs["region"].name if dirs["region"] else region
        images = sorted(p for p in img_dir.iterdir() if is_image_file(p))
        for img_path in images:
            mask_path = find_child_ci(mask_dir, img_path.name)
            if mask_path is None:
                continue
            records.append(
                {
                    "region": region,
                    "region_folder": region_folder,
                    "name": img_path.name,
                    "img_path": img_path,
                    "mask_path": mask_path,
                    "label_dir": dirs["label"],
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    _, temp_df = train_test_split(df, test_size=0.30, random_state=42, shuffle=True)
    _, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, shuffle=True)
    return test_df.reset_index(drop=True)


def _select_stratified_from_test(test_region_df: pd.DataFrame, count: int) -> pd.DataFrame:
    """Pilih subset representatif dari partisi test berdasarkan luas piksel longsor."""
    if len(test_region_df) <= count:
        return test_region_df

    scored: list[tuple[int, int]] = []
    for idx, row in test_region_df.iterrows():
        try:
            with Image.open(row["mask_path"]) as m_im:
                arr = np.asarray(m_im)
            pos_pixels = int((arr > 0).sum())
            scored.append((idx, pos_pixels))
        except Exception:
            continue

    if not scored:
        return test_region_df.iloc[:count]

    scored.sort(key=lambda item: item[1])
    non_zero = [item for item in scored if item[1] > 0]
    pool = non_zero if len(non_zero) >= count else scored

    pick_pos = np.linspace(0, len(pool) - 1, num=count, dtype=int)
    selected_indices: list[int] = []
    for p in pick_pos:
        idx = pool[int(p)][0]
        if idx not in selected_indices:
            selected_indices.append(idx)
    return test_region_df.loc[selected_indices]


def build_sample_data(count_per_region: int = 10, clean: bool = True) -> None:
    """Salin ~10 pasang data test per wilayah, test_split.csv, dan shapefile ke sample_data/."""
    dataset_dir = get_dataset_dir()
    if dataset_dir is None:
        raise FileNotFoundError(
            "Folder 'Dataset Longsor' tidak ditemukan. Jalankan skrip ini secara lokal saat dataset penuh tersedia."
        )

    test_df = _compute_notebook_test_split(dataset_dir)
    if test_df.empty:
        raise ValueError("Tidak ada pasangan citra-mask yang valid pada 'Dataset Longsor'.")

    out_root = ROOT_DIR / "sample_data"
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    test_split_rows: list[dict[str, str]] = []
    total_copied = 0

    for region in DATASET_REGIONS:
        region_df = test_df[test_df["region"] == region]
        if region_df.empty:
            print(f"[Lewati] Tidak ada sampel test untuk '{region}'.")
            continue

        selected_df = _select_stratified_from_test(region_df, count=count_per_region)
        region_folder_name = str(selected_df.iloc[0]["region_folder"])

        dst_img = out_root / region_folder_name / "img"
        dst_lbl = out_root / region_folder_name / "label"
        dst_msk = out_root / region_folder_name / "mask"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        dst_msk.mkdir(parents=True, exist_ok=True)

        copied_region = 0
        for _, row in selected_df.iterrows():
            img_path: Path = row["img_path"]
            mask_path: Path = row["mask_path"]
            label_dir: Path | None = row["label_dir"]

            shutil.copy2(img_path, dst_img / img_path.name)
            shutil.copy2(mask_path, dst_msk / mask_path.name)
            if label_dir is not None:
                lbl_path = find_child_ci(label_dir, img_path.name)
                if lbl_path is not None:
                    shutil.copy2(lbl_path, dst_lbl / lbl_path.name)

            test_split_rows.append({"region": region, "name": img_path.name})
            copied_region += 1

        total_copied += copied_region
        print(f"[{region_folder_name}] Menyalin {copied_region} pasang sampel test ke {out_root / region_folder_name}")

    # Simpan daftar test_split.csv yang terverifikasi dari split notebook
    split_csv_path = out_root / "test_split.csv"
    pd.DataFrame(test_split_rows).to_csv(split_csv_path, index=False)
    print(f"[test_split.csv] Tersimpan ({len(test_split_rows)} baris terverifikasi dari partisi test).")

    # Salin shapefile batas wilayah studi (~3.5 KB) agar peta interaktif tetap lengkap di Streamlit Cloud
    shp_dir = get_shapefile_dir()
    if shp_dir is not None and shp_dir.is_dir():
        dst_shp = out_root / "study areas shp"
        dst_shp.mkdir(parents=True, exist_ok=True)
        shp_count = 0
        for f in shp_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, dst_shp / f.name)
                shp_count += 1
        print(f"[study areas shp] Menyalin {shp_count} berkas shapefile ke {dst_shp}")

    print(f"Selesai! Total {total_copied} pasang sampel disalin ke '{out_root}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Buat subset kecil dataset longsor untuk deployment Streamlit Community Cloud."
    )
    parser.add_argument("--count", type=int, default=10, help="Jumlah pasangan sampel per wilayah (default: 10).")
    parser.add_argument("--no-clean", action="store_true", help="Jangan hapus isi sample_data sebelumnya.")
    args = parser.parse_args()

    build_sample_data(count_per_region=args.count, clean=not args.no_clean)


if __name__ == "__main__":
    main()
