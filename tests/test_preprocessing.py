"""Unit tests cho tiền xử lý ảnh và quản lý tập dữ liệu Corel-1K."""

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
    list_sample_images,
    load_metadata,
)
from src.preprocessing import TARGET_SIZE, preprocess_image


def test_preprocess_preserves_target_shape_and_dtype():
    rectangular = np.random.randint(0, 256, size=(256, 384, 3), dtype=np.uint8)
    out = preprocess_image(rectangular)
    assert out.shape == TARGET_SIZE
    assert out.dtype == np.uint8
    assert out.ndim == 2


def test_preprocess_accepts_bytes_and_pil():
    pil_img = Image.new("RGB", (300, 200), color=(120, 40, 200))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    assert preprocess_image(pil_img).shape == TARGET_SIZE
    assert preprocess_image(raw_bytes).shape == TARGET_SIZE


def test_preprocess_rejects_invalid_inputs():
    with pytest.raises(FileNotFoundError):
        preprocess_image(Path("non_existent_image_12345.jpg"))
    with pytest.raises(ValueError):
        preprocess_image(b"not-an-image")
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((0, 0), dtype=np.uint8))


def test_corel_metadata_and_samples_exist():
    if not DEFAULT_DATASET_DIR.is_dir():
        pytest.skip("dataset/corel-1k not present")
    df = load_metadata(DEFAULT_METADATA_PATH)
    assert len(df) == 1000
    assert df["category"].nunique() == 10
    samples = list_sample_images(DEFAULT_SAMPLE_DIR)
    assert len(samples) == 20
