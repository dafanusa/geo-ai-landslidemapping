"""Siapkan probabilitas U-Net sampel bawaan dengan python scripts/make_gallery_cache.py."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import DATASET_REGIONS, get_region_dirs, is_image_file
from core.gallery import PREDICTIONS, prediction_key
from core.inference import load_model_safe, predict_prob


def main() -> None:
    model, error = load_model_safe()
    if model is None:
        raise RuntimeError(error)
    predictions = {}
    for region in DATASET_REGIONS:
        folder = get_region_dirs(PREDICTIONS.parent, region)["img"]
        if folder is None:
            continue
        for path in sorted(folder.iterdir()):
            if is_image_file(path):
                with Image.open(path) as src:
                    image = src.convert("RGB")
                predictions[prediction_key(image)] = predict_prob(image, model=model, resize_to_original=False)
    if not predictions:
        raise RuntimeError("Tidak ada citra sampel.")
    np.savez_compressed(PREDICTIONS, **predictions)
    print(f"{len(predictions)} prediksi disimpan di {PREDICTIONS}")


if __name__ == "__main__":
    main()
