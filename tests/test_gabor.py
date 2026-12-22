"""[TEMPLATE - Thành viên 4] Unit tests cho module Gabor (`src/features/gabor.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from src.features.gabor import IS_STUB, extract_features


def test_gabor_contract_shape_dtype():
    img = np.random.default_rng(2).integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.ndim == 1
    assert vec.dtype == np.float32
    assert vec.size > 0
    assert np.all(np.isfinite(vec))


@pytest.mark.skipif(IS_STUB, reason="TODO (Thành viên 4): Bỏ skip khi cài đặt Gabor thật")
def test_gabor_behavior_todo():
    # TODO (Thành viên 4): Viết test kiểm tra ngân hàng bộ lọc Gabor, tốc độ và phân biệt hướng vân
    raise NotImplementedError
