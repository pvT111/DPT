"""[TEMPLATE - Thành viên 2] Unit tests cho module Edge (`src/features/edge.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from src.features.edge import IS_STUB, extract_features


def test_edge_contract_shape_dtype():
    img = np.random.default_rng(0).integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.ndim == 1
    assert vec.dtype == np.float32
    assert vec.size > 0
    assert np.all(np.isfinite(vec))


@pytest.mark.skipif(IS_STUB, reason="TODO (Thành viên 2): Bỏ skip khi cài đặt Edge thật")
def test_edge_behavior_todo():
    # TODO (Thành viên 2): Viết test kiểm tra thuật toán Edge (phân biệt biên ngang/dọc, chuẩn hóa, ...)
    raise NotImplementedError
