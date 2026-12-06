"""Modul inferensi U-Net, prapemrosesan citra, validasi unggahan, dan visualisasi hasil."""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from scipy import ndimage
import streamlit as st

from core.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DEFAULT_THRESHOLD,
    IMG_SIZE,
    MAX_SINGLE_UPLOAD_MB,
    PALETTE,
    get_model_path,
)

# Pillow >= 9.1 menggunakan Image.Resampling, namun tetap kompatibel dengan versi lama
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST

# Colormap sederhana dan tenang dari abu-abu muda ke merah deteksi #E5484D
_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "minimal_landslide",
    ["#F7F8FA", "#FCD34D", "#F97316", "#E5484D"],
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Konversi warna hex (#RRGGBB) menjadi tuple RGB (0-255)."""
    cleaned = hex_color.lstrip("#")
    return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)


@st.cache_resource(show_spinner=False)
def _load_keras_model_cached(model_path_str: str) -> Any:
    """Muat model Keras sekali dan cache sebagai resource Streamlit."""
    import tensorflow as tf

    path = Path(model_path_str)
    if not path.is_file():
        raise FileNotFoundError(
            f"Berkas model tidak ditemukan di '{path}'. Pastikan '{path.name}' tersedia di folder models/."
        )
    return tf.keras.models.load_model(str(path), compile=False)


def load_model_safe(model_path: Path | None = None) -> tuple[Any | None, str | None]:
    """Muat model U-Net secara aman; kembalikan (model, pesan_error) tanpa crash."""
    target_path = model_path or get_model_path()
    try:
        model = _load_keras_model_cached(str(target_path))
        return model, None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return (
            None,
            f"Gagal memuat model '{target_path.name}': {exc}. "
            "Periksa kompatibilitas TensorFlow/Keras 3 dan keutuhan berkas .keras.",
        )


def _normalize_array_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalisasi array citra (termasuk 16-bit atau float) ke rentang uint8 [0, 255]."""
    if arr.dtype == np.uint8:
        return arr

    arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    min_val = float(arr_f.min())
    max_val = float(arr_f.max())

    if np.issubdtype(arr.dtype, np.floating) and min_val >= 0.0 and max_val <= 1.0:
        return np.clip(np.round(arr_f * 255.0), 0, 255).astype(np.uint8)

    if min_val >= 0.0 and max_val <= 255.0:
        return np.clip(np.round(arr_f), 0, 255).astype(np.uint8)

    if max_val > min_val:
        scaled = (arr_f - min_val) / (max_val - min_val) * 255.0
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)

    return np.zeros(arr.shape, dtype=np.uint8)


def _to_rgb_pil(img: Image.Image | np.ndarray) -> Image.Image:
    """Konversi berbagai bentuk citra (PIL atau NumPy 1/3/4 band) ke PIL RGB."""
    if isinstance(img, Image.Image):
        if img.mode == "RGB":
            return img
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            return bg
        if img.mode in ("I;16", "I", "F"):
            arr = _normalize_array_to_uint8(np.asarray(img))
            return Image.fromarray(arr).convert("RGB")
        return img.convert("RGB")

    arr = np.asarray(img)
    if arr.ndim == 2:
        arr_u8 = _normalize_array_to_uint8(arr)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            arr_u8 = _normalize_array_to_uint8(arr[:, :, 0])
            return Image.fromarray(arr_u8, mode="L").convert("RGB")
        if channels >= 3:
            arr_u8 = _normalize_array_to_uint8(arr[:, :, :3])
            return Image.fromarray(arr_u8, mode="RGB")
        # 2 kanal: duplikasi kanal pertama agar menjadi RGB
        arr_u8 = _normalize_array_to_uint8(arr)
        rgb = np.stack([arr_u8[:, :, 0], arr_u8[:, :, 1], arr_u8[:, :, 0]], axis=-1)
        return Image.fromarray(rgb, mode="RGB")

    raise ValueError("Dimensi array citra tidak didukung (harus 2D atau 3D).")


def _read_tiff_with_rasterio(file_bytes: bytes) -> tuple[Image.Image, dict[str, Any]]:
    """Baca TIFF/GeoTIFF memakai rasterio (ambil 3 band pertama & ekstrak georeferensi)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                count = src.count
                if count == 0:
                    raise ValueError("Berkas TIFF tidak memiliki band citra.")

                if count >= 3:
                    data = src.read([1, 2, 3])
                    hwc = np.transpose(data, (1, 2, 0))
                elif count == 1:
                    band = src.read(1)
                    hwc = np.stack([band, band, band], axis=-1)
                else:
                    data = src.read([1, 2])
                    hwc = np.stack([data[0], data[1], data[0]], axis=-1)

                rgb_img = Image.fromarray(_normalize_array_to_uint8(hwc), mode="RGB")

                # Cek metadata georeferensi (CRS + affine transform non-identitas)
                has_crs = src.crs is not None
                has_transform = src.transform is not None and src.transform != Affine.identity()
                is_georef = bool(has_crs and has_transform)

                bounds_wgs84 = None
                if is_georef:
                    try:
                        west, south, east, north = transform_bounds(
                            src.crs, "EPSG:4326", *src.bounds, densify_pts=21
                        )
                        bounds_wgs84 = ((float(south), float(west)), (float(north), float(east)))
                    except Exception:
                        is_georef = False

                geo_meta = {
                    "is_georeferenced": is_georef,
                    "crs": str(src.crs) if src.crs else None,
                    "bounds_wgs84": bounds_wgs84,
                    "band_count": int(count),
                    "source_dtype": str(src.dtypes[0]) if src.dtypes else "unknown",
                }
                return rgb_img, geo_meta


def validate_and_load_image(
    file_bytes: bytes,
    filename: str,
    max_mb: float = MAX_SINGLE_UPLOAD_MB,
) -> tuple[Image.Image, dict[str, Any]]:
    """Validasi tipe dan ukuran berkas citra lalu muat sebagai PIL RGB + metadata geo."""
    if not file_bytes:
        raise ValueError(f"Berkas '{filename}' kosong atau gagal dibaca.")

    size_bytes = len(file_bytes)
    max_bytes = int(max_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"Ukuran berkas '{filename}' ({size_mb:.1f} MB) melebihi batas maksimal {max_mb} MB."
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        allowed_txt = ", ".join(ext.lstrip(".").upper() for ext in ALLOWED_IMAGE_EXTENSIONS)
        raise ValueError(
            f"Format '{filename}' tidak didukung. Gunakan berkas citra ({allowed_txt})."
        )

    if suffix in (".tif", ".tiff"):
        try:
            return _read_tiff_with_rasterio(file_bytes)
        except Exception as raster_err:
            # Fallback ke PIL untuk TIFF non-standar
            try:
                with Image.open(io.BytesIO(file_bytes)) as pil_im:
                    pil_im.load()
                    rgb_img = _to_rgb_pil(pil_im)
                    return rgb_img, {
                        "is_georeferenced": False,
                        "crs": None,
                        "bounds_wgs84": None,
                        "band_count": len(rgb_img.getbands()),
                        "source_dtype": "uint8",
                    }
            except Exception:
                raise ValueError(
                    f"Berkas TIFF '{filename}' rusak atau bukan citra yang valid ({raster_err})."
                ) from raster_err

    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_im:
            pil_im = ImageOps.exif_transpose(pil_im)
            pil_im.load()
            rgb_img = _to_rgb_pil(pil_im)
            return rgb_img, {
                "is_georeferenced": False,
                "crs": None,
                "bounds_wgs84": None,
                "band_count": len(pil_im.getbands()),
                "source_dtype": "uint8",
            }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            f"Berkas '{filename}' bukan gambar yang valid atau berkas rusak."
        ) from exc


def preprocess(img: Image.Image | np.ndarray) -> np.ndarray:
    """Konversi citra ke RGB, resize BILINEAR ke IMG_SIZE x IMG_SIZE, dan normalisasi [0, 1]."""
    rgb_img = _to_rgb_pil(img)
    resized = rgb_img.resize((IMG_SIZE, IMG_SIZE), _RESAMPLE_BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def resize_prob(prob: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Resize peta probabilitas float32 kembali ke ukuran asli (height, width) memakai BILINEAR."""
    target_h, target_w = int(output_shape[0]), int(output_shape[1])
    prob_f32 = np.asarray(prob, dtype=np.float32)
    if prob_f32.shape == (target_h, target_w):
        return prob_f32
    pil_prob = Image.fromarray(prob_f32, mode="F").resize((target_w, target_h), _RESAMPLE_BILINEAR)
    resized = np.asarray(pil_prob, dtype=np.float32)
    return np.clip(resized, 0.0, 1.0)


def resize_mask(mask: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Resize mask biner (0/1) kembali ke ukuran asli (height, width) memakai NEAREST."""
    target_h, target_w = int(output_shape[0]), int(output_shape[1])
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if mask_u8.shape == (target_h, target_w):
        return mask_u8
    pil_mask = Image.fromarray(mask_u8, mode="L").resize((target_w, target_h), _RESAMPLE_NEAREST)
    return (np.asarray(pil_mask, dtype=np.uint8) > 0).astype(np.uint8)


def predict_prob(
    img: Image.Image | np.ndarray,
    model: Any = None,
    resize_to_original: bool = True,
) -> np.ndarray:
    """Jalankan inferensi U-Net dan kembalikan peta probabilitas sigmoid 2D float32."""
    if model is None:
        model, err = load_model_safe()
        if model is None:
            raise RuntimeError(err or "Model U-Net gagal dimuat.")

    rgb_img = _to_rgb_pil(img)
    orig_w, orig_h = rgb_img.size

    batch_tensor = preprocess(rgb_img)
    pred = model.predict(batch_tensor, verbose=0)
    pred_arr = np.asarray(pred, dtype=np.float32)

    if pred_arr.ndim == 4:
        prob_256 = pred_arr[0, :, :, 0]
    elif pred_arr.ndim == 3:
        prob_256 = pred_arr[0] if pred_arr.shape[0] == 1 else pred_arr[:, :, 0]
    else:
        prob_256 = pred_arr

    prob_256 = np.clip(prob_256, 0.0, 1.0).astype(np.float32)

    if resize_to_original and (orig_h, orig_w) != prob_256.shape:
        return resize_prob(prob_256, (orig_h, orig_w))
    return prob_256


def to_mask(
    prob: np.ndarray,
    thr: float = DEFAULT_THRESHOLD,
    output_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Konversi peta probabilitas menjadi mask biner uint8 {0, 1} berdasarkan threshold."""
    prob_arr = np.asarray(prob, dtype=np.float32)
    mask = (prob_arr >= float(thr)).astype(np.uint8)
    if output_shape is not None and mask.shape != (int(output_shape[0]), int(output_shape[1])):
        return resize_mask(mask, output_shape)
    return mask


def compute_stats(mask: np.ndarray, px_size: float | None = None) -> dict[str, Any]:
    """Hitung statistik area longsor dan jumlah blob (scipy.ndimage.label)."""
    mask_bool = np.asarray(mask) > 0
    total_pixels = int(mask_bool.size)
    landslide_pixels = int(mask_bool.sum())
    landslide_pct = (100.0 * landslide_pixels / total_pixels) if total_pixels > 0 else 0.0

    # Pelabelan komponen terhubung (4-konektivitas default scipy.ndimage.label)
    _, num_blobs = ndimage.label(mask_bool)

    area_m2: float | None = None
    area_ha: float | None = None
    if px_size is not None and float(px_size) > 0:
        px = float(px_size)
        area_m2 = landslide_pixels * (px * px)
        area_ha = area_m2 / 10_000.0

    return {
        "total_pixels": total_pixels,
        "landslide_pixels": landslide_pixels,
        "landslide_pct": float(landslide_pct),
        "blob_count": int(num_blobs),
        "area_m2": area_m2,
        "area_ha": area_ha,
    }


def run_inference_pipeline(
    img: Image.Image,
    threshold: float = DEFAULT_THRESHOLD,
    px_size: float | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Jalankan prediksi sekali dan kembalikan prob_256, prob, mask, serta statistik ukuran asli."""
    rgb_img = _to_rgb_pil(img)
    orig_hw = (rgb_img.height, rgb_img.width)

    prob_256 = predict_prob(rgb_img, model=model, resize_to_original=False)
    prob_orig = resize_prob(prob_256, orig_hw)
    mask_orig = to_mask(prob_256, thr=threshold, output_shape=orig_hw)
    stats = compute_stats(mask_orig, px_size=px_size)

    return {
        "prob_256": prob_256,
        "prob": prob_orig,
        "mask": mask_orig,
        "stats": stats,
        "orig_hw": orig_hw,
    }


def create_mask_image(mask: np.ndarray) -> Image.Image:
    """Buat citra mask biner (hitam 0, putih 255) untuk tampilan dan unduhan PNG."""
    mask_u8 = ((np.asarray(mask) > 0).astype(np.uint8)) * 255
    return Image.fromarray(mask_u8, mode="L")


def create_overlay_image(
    img: Image.Image | np.ndarray,
    mask: np.ndarray,
    alpha: float = float(PALETTE["overlay_alpha"]),
    color_hex: str = str(PALETTE["landslide"]),
) -> Image.Image:
    """Tempelkan overlay warna deteksi longsor transparan di atas citra RGB asli."""
    rgb_img = _to_rgb_pil(img)
    base = np.asarray(rgb_img, dtype=np.float32)
    mask_bool = np.asarray(mask) > 0
    if mask_bool.shape != base.shape[:2]:
        mask_bool = resize_mask(mask_bool.astype(np.uint8), base.shape[:2]) > 0

    r, g, b = _hex_to_rgb(color_hex)
    overlay_color = np.array([r, g, b], dtype=np.float32)

    out = base.copy()
    if mask_bool.any():
        out[mask_bool] = (1.0 - alpha) * base[mask_bool] + alpha * overlay_color

    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), mode="RGB")


def create_overlay_rgba(
    mask: np.ndarray,
    alpha: float = float(PALETTE["overlay_alpha"]),
    color_hex: str = str(PALETTE["landslide"]),
) -> np.ndarray:
    """Hasilkan array RGBA (H, W, 4) uint8 khusus untuk overlay peta Folium."""
    mask_bool = np.asarray(mask) > 0
    h, w = mask_bool.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    r, g, b = _hex_to_rgb(color_hex)
    alpha_u8 = int(round(np.clip(alpha, 0.0, 1.0) * 255))
    rgba[mask_bool] = [r, g, b, alpha_u8]
    return rgba


def create_heatmap_bytes(prob: np.ndarray, dpi: int = 150) -> bytes:
    """Render peta probabilitas sigmoid dengan colormap sederhana + colorbar menjadi bytes PNG."""
    prob_arr = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    h, w = prob_arr.shape
    aspect = w / max(h, 1)
    fig_h = 4.2
    fig_w = max(4.2, min(6.2, fig_h * aspect + 0.9))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(prob_arr, cmap=_HEATMAP_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear")
    ax.set_axis_off()

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Probabilitas", fontsize=9, color="#374151")
    cbar.ax.tick_params(labelsize=8, colors="#4B5563")
    cbar.outline.set_edgecolor("#E5E7EB")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def image_to_png_bytes(img: Image.Image) -> bytes:
    """Konversi objek PIL Image menjadi bytes PNG."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def compute_sample_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Hitung Dice, IoU, Precision, Recall, dan Pixel Accuracy antara ground truth dan prediksi."""
    gt = np.asarray(y_true) > 0
    pr = np.asarray(y_pred) > 0

    tp = int(np.logical_and(gt, pr).sum())
    fp = int(np.logical_and(~gt, pr).sum())
    fn = int(np.logical_and(gt, ~pr).sum())
    tn = int(np.logical_and(~gt, ~pr).sum())
    total = tp + fp + fn + tn

    union = tp + fp + fn
    denom_dice = (2 * tp) + fp + fn

    if union == 0:
        iou = 1.0
        dice = 1.0
    else:
        iou = tp / union
        dice = (2 * tp) / denom_dice if denom_dice > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if gt.sum() == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if pr.sum() == 0 else 0.0)
    pixel_acc = (tp + tn) / total if total > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_accuracy": float(pixel_acc),
    }


def create_error_map_image(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[Image.Image, dict[str, int]]:
    """Buat peta kesalahan RGB (TP hijau, FP merah, FN biru, TN gelap) sesuai notebook."""
    gt = np.asarray(y_true) > 0
    pr = np.asarray(y_pred) > 0
    if gt.shape != pr.shape:
        pr = resize_mask(pr.astype(np.uint8), gt.shape) > 0

    tp = gt & pr
    fp = (~gt) & pr
    fn = gt & (~pr)
    tn = (~gt) & (~pr)

    canvas = np.full((*gt.shape, 3), 24, dtype=np.uint8)
    canvas[tp] = [16, 185, 129]   # Hijau lembut: TP
    canvas[fp] = [229, 72, 77]    # Merah (#E5484D): FP
    canvas[fn] = [59, 130, 246]   # Biru: FN

    counts = {
        "TP": int(tp.sum()),
        "TN": int(tn.sum()),
        "FP": int(fp.sum()),
        "FN": int(fn.sum()),
    }
    return Image.fromarray(canvas, mode="RGB"), counts

