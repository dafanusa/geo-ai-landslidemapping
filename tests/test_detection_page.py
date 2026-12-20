"""Uji alur unggah Deteksi tanpa memuat model TensorFlow."""

import io

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from core import detection_views, inference
from core.config import BASE_DIR, IMG_SIZE, MAX_BATCH_FILES


def _page():
    return AppTest.from_file(str(BASE_DIR / "pages/2_deteksi.py"), default_timeout=20).run()


def _png(name):
    data = io.BytesIO()
    Image.new("RGB", (32, 32)).save(data, format="PNG")
    return name, data.getvalue(), "image/png"


def test_upload_mode_tracks_images_and_resets_previous_results(monkeypatch):
    monkeypatch.setattr(inference, "load_model_safe", lambda: (object(), None))
    monkeypatch.setattr(
        inference, "predict_prob",
        lambda *args, **kwargs: np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32),
    )
    monkeypatch.setattr(detection_views, "render_single_result", lambda *args: None)
    monkeypatch.setattr(detection_views, "render_batch_results", lambda *args: None)
    page = _page()
    assert len(page.file_uploader) == 1
    assert not page.button

    first, second = _png("a.PNG"), _png("b.png")
    coords = ("a.pgw", b"1\n0\n0\n-1\n100\n2", "text/plain")
    page.file_uploader[0].set_value([coords]).run()
    assert page.warning and not page.button
    page.file_uploader[0].set_value([first, coords]).run()
    assert page.button[0].label == "Proses Citra"
    page.button[0].click().run()
    assert not page.exception
    assert page.session_state["detection_results"][0]["status"] == "Berhasil"
    mask = page.session_state["detection_results"][0]["mask"]
    page.run()
    assert page.session_state["detection_results"][0]["mask"] is mask
    page.slider[0].set_value(0.75).run()
    assert page.session_state["detection_results"][0]["mask"] is not mask

    page.file_uploader[0].set_value([first, coords, second]).run()
    assert page.button[0].label == "Proses 2 Citra"
    assert "detection_results" not in page.session_state
    page.button[0].click().run()
    assert not page.exception
    assert [item["filename"] for item in page.session_state["detection_results"]] == ["a.PNG", "b.png"]

    page.file_uploader[0].set_value([second]).run()
    assert page.button[0].label == "Proses Citra"
    page.file_uploader[0].clear().run()
    assert not page.button and not page.exception


def test_upload_limit_counts_only_images():
    page = _page()
    images = [_png(f"{i}.png") for i in range(MAX_BATCH_FILES)]
    page.file_uploader[0].set_value([*images, ("0.prj", b"EPSG:4326", "text/plain")]).run()
    assert page.button[0].label == f"Proses {MAX_BATCH_FILES} Citra"
    page.file_uploader[0].set_value([*images, _png("extra.png")]).run()
    assert page.error and not page.button and not page.exception
