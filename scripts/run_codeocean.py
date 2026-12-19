"""Skrip eksekusi Reproducible Run Code Ocean untuk evaluasi model U-Net & ringkasan terrain."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Pastikan Matplotlib berjalan headless tanpa X11 di Code Ocean / server
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def _locate_project_root() -> Path:
    """Temukan direktori yang memuat paket 'core' (mendukung struktur lokal maupun Code Ocean /code)."""
    candidates = [
        Path(__file__).resolve().parent.parent,
        Path("/code"),
        Path.cwd(),
        Path("/"),
    ]
    for cand in candidates:
        if (cand / "core" / "inference.py").is_file():
            return cand
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _locate_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (  # noqa: E402
    DATASET_REGIONS,
    DEFAULT_THRESHOLD,
    DISCLAIMER_TEXT,
    MODEL_FILENAME,
    PALETTE,
    find_child_ci,
    get_region_dirs,
    is_image_file,
)
from core.inference import (  # noqa: E402
    compute_sample_metrics,
    create_error_map_image,
    create_overlay_image,
    predict_prob,
    to_mask,
)
from core.metrics import (  # noqa: E402
    get_metric_pairs,
    load_eval_metrics,
    load_training_history,
)
from core.terrain import load_region_cache  # noqa: E402


def _resolve_dir_ci(names: tuple[str, ...]) -> Path | None:
    """Cari folder di lokasi standar Code Ocean (/data, /code, /) maupun root proyek."""
    roots = [
        Path("/data"),
        PROJECT_ROOT,
        Path("/code"),
        Path("/"),
        Path.cwd(),
    ]
    for root in roots:
        if not root.exists():
            continue
        for name in names:
            found = find_child_ci(root, name)
            if found is not None and found.is_dir():
                return found
    return None


def _default_results_dir() -> Path:
    """Gunakan /results jika berjalan di kontainer Code Ocean, selain itu ./results."""
    co_results = Path("/results")
    if co_results.is_dir() and os.access(co_results, os.W_OK):
        return co_results
    return PROJECT_ROOT / "results"


def _save_training_plots(history_df: pd.DataFrame, out_path: Path) -> None:
    """Simpan grafik training vs validation dari training_history_aug.csv."""
    pairs = get_metric_pairs(history_df)
    if not pairs:
        return

    n_panels = len(pairs)
    ncols = 2 if n_panels > 1 else 1
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.2 * nrows), dpi=160)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (train_col, val_col, label) in zip(axes_arr, pairs):
        ax.plot(history_df["epoch"], history_df[train_col], label=f"Train ({train_col})", color="#64748B", lw=2)
        if val_col is not None:
            ax.plot(history_df["epoch"], history_df[val_col], label=f"Val ({val_col})", color="#1E3A8A", lw=2.2)
        ax.set_title(f"{label} per Epoch", fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    for ax in axes_arr[len(pairs) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _save_region_visual_grid(region: str, items: list[dict[str, object]], out_path: Path) -> None:
    """Simpan grid perbandingan (Citra Asli, Ground Truth, Prediksi Overlay, Error Map)."""
    if not items:
        return
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.3 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    titles = ["Citra Asli", "Ground Truth", "Overlay Prediksi U-Net", "Error Map (TP/FP/FN)"]
    for c_idx, title in enumerate(titles):
        axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold", color="#0F172A")

    for r_idx, it in enumerate(items):
        axes[r_idx, 0].imshow(it["orig"])
        axes[r_idx, 0].set_ylabel(f"{it['filename']}\nDice={it['dice']:.3f}", fontsize=9)
        axes[r_idx, 1].imshow(it["gt"], cmap="gray", vmin=0, vmax=1)
        axes[r_idx, 2].imshow(it["overlay"])
        axes[r_idx, 3].imshow(it["err_map"])
        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(f"Hasil Deteksi Sampel CAS — Wilayah {region}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def run_reproducible_evaluation(out_dir: Path, threshold: float = DEFAULT_THRESHOLD) -> None:
    """Jalankan evaluasi U-Net pada sample_data serta ekspor hasil lengkap ke folder results."""
    import tensorflow as tf

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = _resolve_dir_ci(("Models", "models"))
    sample_dir = _resolve_dir_ci(("sample_data", "Dataset Longsor"))

    if models_dir is None:
        raise FileNotFoundError("Folder Models/ tidak ditemukan di /data maupun root proyek.")
    model_path = find_child_ci(models_dir, MODEL_FILENAME)
    if model_path is None or not model_path.is_file():
        raise FileNotFoundError(f"Berkas model '{MODEL_FILENAME}' tidak ditemukan di '{models_dir}'.")

    print(f"Memuat model U-Net: {model_path}")
    model = tf.keras.models.load_model(str(model_path), compile=False)

    # 1) Salin & plot metrik referensi + riwayat pelatihan dari Models/
    metrics_src = find_child_ci(models_dir, "unet_aug_metrics.csv")
    metrics_df = load_eval_metrics(metrics_src)
    if metrics_df is not None and not metrics_df.empty:
        metrics_df.to_csv(out_dir / "test_metrics_reference.csv", index=False)

    history_src = find_child_ci(models_dir, "training_history_aug.csv")
    history_df = load_training_history(history_src)
    if history_df is not None and not history_df.empty:
        history_df.to_csv(out_dir / "training_history.csv", index=False)
        _save_training_plots(history_df, out_dir / "training_history_plots.png")

    # 2) Inferensi & evaluasi pada sample_data
    sample_rows: list[dict[str, object]] = []
    if sample_dir is not None:
        for reg in DATASET_REGIONS:
            dirs = get_region_dirs(sample_dir, reg)
            img_dir = dirs.get("img")
            mask_dir = dirs.get("mask")
            if img_dir is None:
                continue

            img_files = sorted(p for p in img_dir.iterdir() if is_image_file(p))
            visuals: list[dict[str, object]] = []
            for idx, img_path in enumerate(img_files):
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                prob = predict_prob(rgb, model=model, resize_to_original=True)
                pred_mask = to_mask(prob, thr=threshold)

                row_info: dict[str, object] = {
                    "region": reg,
                    "filename": img_path.name,
                    "landslide_pct_pred": round(float(pred_mask.mean() * 100.0), 3),
                }

                gt_path = mask_dir / img_path.name if mask_dir is not None else None
                if gt_path is not None and gt_path.is_file():
                    with Image.open(gt_path) as gm:
                        gt_arr = np.asarray(gm.convert("L"))
                    thr_gt = 127.5 if float(gt_arr.max()) > 1.0 else 0.5
                    gt_bin = (gt_arr > thr_gt).astype(np.uint8)
                    m = compute_sample_metrics(gt_bin, pred_mask)
                    row_info.update(
                        {
                            "dice": round(m["dice"], 4),
                            "iou": round(m["iou"], 4),
                            "precision": round(m["precision"], 4),
                            "recall": round(m["recall"], 4),
                            "pixel_accuracy": round(m["pixel_accuracy"], 4),
                        }
                    )
                    if idx < 4:
                        overlay = create_overlay_image(rgb, pred_mask, alpha=float(PALETTE["overlay_alpha"]))
                        err_map, _ = create_error_map_image(gt_bin, pred_mask)
                        visuals.append(
                            {
                                "filename": img_path.name,
                                "orig": np.asarray(rgb),
                                "gt": gt_bin,
                                "overlay": np.asarray(overlay),
                                "err_map": np.asarray(err_map),
                                "dice": m["dice"],
                            }
                        )

                sample_rows.append(row_info)

            if visuals:
                _save_region_visual_grid(reg, visuals, out_dir / f"sample_predictions_{reg.lower()}.png")

    sample_df = pd.DataFrame(sample_rows)
    if not sample_df.empty:
        sample_df.to_csv(out_dir / "sample_evaluation_metrics.csv", index=False)

    # 3) Ringkasan statistik DEMNAS cache (jika tersedia)
    dem_rows: list[dict[str, object]] = []
    if sample_dir is not None:
        dem_cache_dir = find_child_ci(sample_dir, "dem_cache")
        if dem_cache_dir is not None and dem_cache_dir.is_dir():
            for reg in DATASET_REGIONS:
                reg_cache = find_child_ci(dem_cache_dir, reg)
                if reg_cache is None:
                    continue
                cdata = load_region_cache(reg_cache)
                if cdata is not None and cdata.get("zonal_stats"):
                    st_row = {"region": cdata.get("region", reg), **cdata["zonal_stats"]}
                    dem_rows.append(st_row)
    if dem_rows:
        pd.DataFrame(dem_rows).to_csv(out_dir / "dem_terrain_summary.csv", index=False)

    # 4) Laporan ringkas teks
    lines = [
        "=== CODE OCEAN REPRODUCIBLE RUN SUMMARY ===",
        f"Model file       : {model_path.name}",
        f"Sample evaluated : {len(sample_df)} citra",
    ]
    if not sample_df.empty and "dice" in sample_df.columns:
        lines.append(f"Mean Sample Dice : {sample_df['dice'].mean():.4f}")
        lines.append(f"Mean Sample IoU  : {sample_df['iou'].mean():.4f}")
    if metrics_df is not None and not metrics_df.empty:
        lines.append("\n--- Reference Test Metrics (unet_aug_metrics.csv) ---")
        for _, r in metrics_df.iterrows():
            lines.append(f"{r['Metrik']:16s}: {float(r['Nilai']):.4f}")
    lines.append(f"\nDisclaimer: {DISCLAIMER_TEXT}")
    (out_dir / "summary_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Selesai. Output tersimpan di: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Code Ocean Reproducible Run untuk Deteksi Longsor U-Net")
    parser.add_argument("--out-dir", type=Path, default=_default_results_dir(), help="Direktori output hasil")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Threshold probabilitas U-Net")
    args = parser.parse_args()
    run_reproducible_evaluation(out_dir=args.out_dir, threshold=args.threshold)


if __name__ == "__main__":
    main()
