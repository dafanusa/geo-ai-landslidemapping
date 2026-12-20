"""Cache Galeri harus sesuai dengan input dan model yang sedang aktif."""

import numpy as np
from PIL import Image

from core import gallery
from core.config import IMG_SIZE


def test_prediction_requires_matching_input_and_model(tmp_path, monkeypatch):
    model = tmp_path / "test.keras"
    model.write_bytes(b"model A")
    monkeypatch.setattr(gallery, "get_model_path", lambda: model)
    monkeypatch.setattr(gallery, "PREDICTIONS", tmp_path / "predictions.npz")
    image = Image.new("RGB", (32, 32), "red")
    assert gallery.sample_prediction(image) is None

    prob = np.full((IMG_SIZE, IMG_SIZE), 0.47, dtype=np.float32)
    np.savez_compressed(gallery.PREDICTIONS, **{gallery.prediction_key(image): prob})
    np.testing.assert_array_equal(gallery.sample_prediction(image), prob)
    assert gallery.sample_prediction(Image.new("RGB", (32, 32), "blue")) is None
    model.write_bytes(b"model pengganti")
    assert gallery.sample_prediction(image) is None
