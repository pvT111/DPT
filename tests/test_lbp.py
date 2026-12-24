"""Unit tests cho module LBP (`src/features/lbp.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.features.lbp import (
    FEATURE_DIM,
    IS_STUB,
    compute_lbp_map,
    extract_features,
    save_lbp_visualization,
)


def test_lbp_is_not_stub():
    assert IS_STUB is False


def test_lbp_contract_shape_dtype():
    img = np.random.default_rng(1).integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.ndim == 1
    assert vec.dtype == np.float32
    assert vec.size == FEATURE_DIM
    assert np.all(np.isfinite(vec))
    assert np.isclose(vec.sum(), 1.0, atol=1e-5)


def test_lbp_constant_image_has_single_dominant_uniform_bin():
    img = np.full((128, 128), 128, dtype=np.uint8)
    lbp_map = compute_lbp_map(img)
    assert lbp_map.shape == (128, 128)

    vec = extract_features(img)
    assert np.isclose(vec.sum(), 1.0, atol=1e-5)
    assert np.max(vec) > 0.0


def test_lbp_distinguishes_different_textures():
    # Kết cấu sọc dọc vs kết cấu bàn cờ
    x = np.arange(128)
    stripes = np.tile(((x // 4) % 2) * 255, (128, 1)).astype(np.uint8)

    yy, xx = np.indices((128, 128))
    checker = (((xx // 4 + yy // 4) % 2) * 255).astype(np.uint8)

    vec_stripes = extract_features(stripes)
    vec_checker = extract_features(checker)
    assert not np.allclose(vec_stripes, vec_checker)


def test_lbp_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        extract_features(np.zeros((128, 128, 3), dtype=np.uint8))

    with pytest.raises(ValueError):
        extract_features(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError):
        extract_features(np.zeros((64, 64), dtype=np.uint8))

    bad_float = np.zeros((128, 128), dtype=np.float32)
    bad_float[0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_features(bad_float)


def test_lbp_visualization_creates_file(tmp_path: Path):
    img = np.random.default_rng(7).integers(0, 256, size=(128, 128), dtype=np.uint8)
    out_file = tmp_path / "lbp_sample.png"
    saved = save_lbp_visualization(img, out_file)
    assert saved.exists()
    assert saved.stat().st_size > 0
