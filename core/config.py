"""Konfigurasi terpusat, konstanta model, palet desain, dan resolusi path toleran huruf/spasi."""

from __future__ import annotations

from pathlib import Path

# Direktori root proyek
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Identitas aplikasi dan konstanta model
APP_TITLE: str = "Geo-AI Landslide Mapping"
DEVELOPERS = ("Rizqullah Atsir Dafa Childyasa Nusa", "Ayesha Fahrelia Ningrum")
INSTITUTION = "Universitas Muhammadiyah Malang"
APP_SUBTITLE: str = "Segmentasi area longsor dari citra satelit/udara berbasis U-Net"
MODEL_FILENAME: str = "unet_aug_best.keras"
METRICS_FILENAME: str = "unet_aug_metrics.csv"
HISTORY_FILENAME: str = "training_history_aug.csv"

# Dimensi input model U-Net (mudah diubah dari satu tempat)
IMG_SIZE: int = 256

# Parameter default deteksi
DEFAULT_THRESHOLD: float = 0.50
MIN_THRESHOLD: float = 0.10
MAX_THRESHOLD: float = 0.90
THRESHOLD_STEP: float = 0.05

# Batas unggahan
MAX_SINGLE_UPLOAD_MB: int = 20
MAX_BATCH_FILES: int = 30
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

# Pilihan wilayah dan informasi dataset latih (sumber faktual)
REGION_OPTIONS: list[str] = ["Lombok", "Palu", "Wilayah lain"]
DATASET_REGIONS: tuple[str, ...] = ("Lombok", "Palu")
TRAINING_DATASET_INFO: dict[str, str | int] = {
    "lombok_pairs": 436,
    "palu_pairs": 817,
    "split_ratio": "70% latih / 15% validasi / 15% uji",
}

# Palet antarmuka dan warna semantik peta
PALETTE: dict[str, str | float] = {
    "bg_primary": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "bg_secondary": "#F8FAFC",
    "navy_dark": "#0F172A",
    "navy_mid": "#1E293B",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "border": "#E2E8F0",
    "gold": "#D4AF37",
    "gold_light": "#F4D77D",
    "gold_hover": "#B89428",
    "accent": "#1E3A8A",
    "accent_hover": "#172554",
    "accent_light": "#DBEAFE",
    "landslide": "#E5484D",
    "overlay_alpha": 0.45,
    "warning_bg": "#FEF9E7",
    "warning_border": "#F5E6A8",
    "warning_text": "#7A5C00",
    "chart_gray": "#64748B",
}

# Teks peringatan wajib dan panduan input
DISCLAIMER_TEXT: str = (
    "Model dilatih hanya pada data Lombok dan Palu (citra CAS, RGB). "
    "Hasil pada wilayah lain, sumber citra, resolusi, atau kondisi awan/bayangan yang berbeda "
    "bersifat indikatif dan belum divalidasi. "
    "Bukan untuk keputusan mitigasi bencana tanpa verifikasi lapangan."
)

OTHER_REGION_WARNING: str = (
    "Anda memilih 'Wilayah lain'. Model belum divalidasi di luar cakupan citra CAS Lombok "
    "dan Palu; gunakan hasil deteksi semata-mata sebagai indikasi awal dan lanjutkan "
    "dengan verifikasi lapangan."
)

INPUT_GUIDANCE_ITEMS: list[str] = [
    "Gunakan citra RGB (3 kanal warna) berformat JPG, PNG, atau TIF/TIFF.",
    "Resolusi spasial citra sebaiknya mendekati citra CAS Lombok dan Palu agar proporsi fitur tanah/vegetasi tetap sebanding.",
    "Pilih area dengan tutupan awan dan bayangan awan seminimal mungkin untuk mengurangi positif palsu.",
]


def _normalize_name(name: str) -> str:
    """Normalisasi nama berkas/folder: huruf kecil dan rapikan spasi."""
    return " ".join(name.strip().lower().split())


def _compact_name(name: str) -> str:
    """Normalisasi nama tanpa spasi untuk toleransi perbedaan spasi."""
    return "".join(name.strip().lower().split())


def find_child_ci(parent: Path, target_name: str) -> Path | None:
    """Cari anak direktori/berkas tanpa peka huruf besar/kecil dan toleran spasi."""
    if not parent.exists() or not parent.is_dir():
        return None

    target_norm = _normalize_name(target_name)
    target_compact = _compact_name(target_name)

    try:
        entries = sorted(parent.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return None

    # Prioritas 1: cocok persis setelah normalisasi huruf kecil + spasi tunggal
    for entry in entries:
        if _normalize_name(entry.name) == target_norm:
            return entry

    # Prioritas 2: cocok jika spasi dihilangkan seluruhnya
    for entry in entries:
        if _compact_name(entry.name) == target_compact:
            return entry

    return None


def resolve_path_ci(base: Path, *parts: str) -> Path | None:
    """Telusuri segmen path dari direktori dasar secara case-insensitive."""
    current = base
    for part in parts:
        found = find_child_ci(current, part)
        if found is None:
            return None
        current = found
    return current


def get_models_dir() -> Path | None:
    """Ambil path folder models/Models yang ditemukan, atau None jika tidak ada."""
    return resolve_path_ci(BASE_DIR, "models")


def get_model_path() -> Path:
    """Ambil path file model Keras (selalu mengembalikan Path valid/tujuan)."""
    resolved = resolve_path_ci(BASE_DIR, "models", MODEL_FILENAME)
    if resolved is not None:
        return resolved
    models_dir = get_models_dir() or (BASE_DIR / "models")
    return models_dir / MODEL_FILENAME


def get_metrics_csv_path() -> Path | None:
    """Ambil path unet_aug_metrics.csv secara case-insensitive."""
    return resolve_path_ci(BASE_DIR, "models", METRICS_FILENAME)


def get_history_csv_path() -> Path | None:
    """Ambil path training_history_aug.csv secara case-insensitive."""
    return resolve_path_ci(BASE_DIR, "models", HISTORY_FILENAME)


def get_dataset_dir() -> Path | None:
    """Ambil path folder 'Dataset Longsor' secara case-insensitive."""
    return resolve_path_ci(BASE_DIR, "Dataset Longsor")


def get_sample_dir() -> Path | None:
    """Ambil path folder 'sample_data' secara case-insensitive."""
    return resolve_path_ci(BASE_DIR, "sample_data")


def is_image_file(path: Path) -> bool:
    """Periksa apakah path merupakan file citra yang didukung (mengabaikan .aux.xml)."""
    return path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


def _has_region_images(root: Path | None) -> bool:
    """Pastikan direktori root memiliki minimal satu subfolder wilayah berisi citra."""
    if root is None or not root.is_dir():
        return False
    for region in DATASET_REGIONS:
        img_dir = resolve_path_ci(root, region, "img")
        if img_dir is not None and img_dir.is_dir():
            if any(is_image_file(p) for p in img_dir.iterdir()):
                return True
    return False


def get_active_data_root() -> tuple[Path | None, str]:
    """Kembalikan root dataset aktif: prioritas 'Dataset Longsor', fallback ke 'sample_data'."""
    dataset_dir = get_dataset_dir()
    if _has_region_images(dataset_dir):
        return dataset_dir, "Dataset Longsor"

    sample_dir = get_sample_dir()
    if _has_region_images(sample_dir):
        return sample_dir, "sample_data"

    return None, "tidak tersedia"


def get_region_dirs(root: Path, region_name: str) -> dict[str, Path | None]:
    """Ambil subfolder img, label, dan mask untuk wilayah tertentu."""
    region_dir = find_child_ci(root, region_name)
    if region_dir is None:
        return {"region": None, "img": None, "label": None, "mask": None}
    return {
        "region": region_dir,
        "img": find_child_ci(region_dir, "img"),
        "label": find_child_ci(region_dir, "label"),
        "mask": find_child_ci(region_dir, "mask"),
    }


def get_shapefile_dir() -> Path | None:
    """Cari folder 'study areas shp' di Dataset Longsor, sample_data, atau root proyek."""
    candidates = [
        resolve_path_ci(BASE_DIR, "Dataset Longsor", "study areas shp"),
        resolve_path_ci(BASE_DIR, "sample_data", "study areas shp"),
        resolve_path_ci(BASE_DIR, "study areas shp"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            if any(p.suffix.lower() == ".shp" for p in candidate.iterdir() if p.is_file()):
                return candidate
    return None


def get_test_split_path() -> Path | None:
    """Cari berkas test_split.csv di sample_data atau Dataset Longsor."""
    candidates = [
        resolve_path_ci(BASE_DIR, "sample_data", "test_split.csv"),
        resolve_path_ci(BASE_DIR, "Dataset Longsor", "test_split.csv"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def get_dem_dir() -> Path | None:
    """Cari folder DEM mentah: prioritas 'Dataset Longsor/DEMNAS/', fallback 'sample_data/dem/'."""
    candidates = [
        resolve_path_ci(BASE_DIR, "Dataset Longsor", "DEMNAS"),
        resolve_path_ci(BASE_DIR, "sample_data", "dem"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            has_tif = any(
                p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                for p in candidate.iterdir()
            )
            if has_tif:
                return candidate
    return None


def get_dem_cache_dir() -> Path | None:
    """Cari folder cache DEM turunan ringan: prioritas 'cache/dem' lalu 'sample_data/dem_cache'."""
    candidates = [
        resolve_path_ci(BASE_DIR, "cache", "dem"),
        resolve_path_ci(BASE_DIR, "sample_data", "dem_cache"),
        resolve_path_ci(BASE_DIR, "cache"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            # Pastikan minimal ada satu subfolder wilayah dengan metadata.json
            for sub in candidate.iterdir():
                if sub.is_dir() and find_child_ci(sub, "metadata.json") is not None:
                    return candidate
    return None


TERRAIN_CONTEXT_NOTE: str = (
    "Layer terrain berasal dari DEM dan berfungsi sebagai konteks. "
    "Model U-Net tidak memakai DEM sebagai input. "
    "Zona kerawanan hanya indikatif berdasarkan kemiringan lereng."
)
