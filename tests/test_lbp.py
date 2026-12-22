"""[TEMPLATE - Thành viên 3] Unit tests cho module LBP (`src/features/lbp.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from src.features.lbp import IS_STUB, extract_features


def test_lbp_contract_shape_dtype():
    img = np.random.default_rng(1).integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.ndim == 1
    assert vec.dtype == np.float32
    assert vec.size > 0
    assert np.all(np.isfinite(vec))


@pytest.mark.skipif(IS_STUB, reason="TODO (Thành viên 3): Bỏ skip khi cài đặt LBP thật")
def test_lbp_behavior_todo():
    # TODO (Thành viên 3): Viết test kiểm tra histogram uniform LBP, chuẩn hóa và phân biệt kết cấu
    raise NotImplementedError
