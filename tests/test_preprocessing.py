"""Tests for unified preprocessing and dataset loader."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dataset_loader import (
    DEFAULT_DATASET_DIR,
    DEFAULT_METADATA_PATH,
    DEFAULT_SAMPLE_DIR,
    load_metadata,
    list_sample_images,
)
from src.preprocessing import TARGET_SIZE, preprocess_image


def test_preprocess_preserves_target_shape_and_dtype():
    rectangular = np.random.randint(0, 256, size=(256, 384, 3), dtype=np.uint8)
    out = preprocess_image(rectangular)
    assert out.shape == TARGET_SIZE
    assert out.dtype == np.uint8
    assert out.ndim == 2


def test_preprocess_accepts_bytes_stream_and_pil():
    pil_img = Image.new("RGB", (300, 200), color=(120, 40, 200))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    from_pil = preprocess_image(pil_img)
    from_bytes = preprocess_image(raw_bytes)
    buf.seek(0)
    from_stream = preprocess_image(buf)

    assert from_pil.shape == TARGET_SIZE
    assert from_bytes.shape == TARGET_SIZE
    assert from_stream.shape == TARGET_SIZE
    assert np.array_equal(from_bytes, from_stream)


def test_preprocess_letterbox_method():
    portrait = np.full((384, 256, 3), 180, dtype=np.uint8)
    out = preprocess_image(portrait, method="letterbox")
    assert out.shape == TARGET_SIZE
    assert out.dtype == np.uint8


def test_preprocess_rejects_invalid_inputs():
    with pytest.raises(FileNotFoundError):
        preprocess_image(Path("non_existent_image_12345.jpg"))
    with pytest.raises(ValueError):
        preprocess_image(b"not-an-image")
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((64, 64), dtype=np.uint8), method="stretch")


def test_corel_metadata_and_samples_exist():
    if not DEFAULT_DATASET_DIR.is_dir():
        pytest.skip("dataset/corel-1k not copied yet")
    df = load_metadata(DEFAULT_METADATA_PATH)
    assert len(df) == 1000
    assert df["category"].nunique() == 10
    samples = list_sample_images(DEFAULT_SAMPLE_DIR)
    assert len(samples) == 20
