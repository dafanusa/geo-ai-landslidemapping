"""Prediksi sampel bawaan dengan validasi model dan input U-Net."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from core.config import BASE_DIR, IMG_SIZE, get_model_path
from core.inference import preprocess

PREDICTIONS = BASE_DIR / "sample_data" / "predictions.npz"


@lru_cache(maxsize=2)
def _model_digest(path: Path, mtime_ns: int, size: int) -> str:
    # Baca model sekali per versi berkas, tanpa memuat TensorFlow.
    digest = hashlib.sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_key(image: Image.Image) -> str:
    path = get_model_path()
    stat = path.stat()
    model = _model_digest(path, stat.st_mtime_ns, stat.st_size)
    return model + "_" + hashlib.sha256(preprocess(image).tobytes()).hexdigest()


def sample_prediction(image: Image.Image) -> np.ndarray | None:
    """Kembalikan probabilitas asli. Sampel tanpa cache tetap diprediksi langsung."""
    try:
        with np.load(PREDICTIONS, allow_pickle=False) as archive:
            prob = archive[prediction_key(image)]
    except (OSError, KeyError, ValueError, BadZipFile, EOFError):
        return None
    if prob.shape != (IMG_SIZE, IMG_SIZE) or prob.dtype != np.float32:
        return None
    return prob
