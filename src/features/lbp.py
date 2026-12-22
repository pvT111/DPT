"""[STUB - Thành viên 3] Module trích xuất đặc trưng kết cấu cục bộ (LBP).

Hướng dẫn cho Thành viên 3 (nhánh `feature/lbp`):
1. Chọn bán kính R, số điểm lân cận P và kiểu LBP (`uniform`).
2. Tính ảnh mã LBP và tạo histogram phân bố mã LBP.
3. Chuẩn hóa histogram và trả về mảng 1D `np.float32`, không NaN/Inf, kích thước cố định.
4. Cập nhật `IS_STUB = False` và hoàn thiện `tests/test_lbp.py`.
"""

from __future__ import annotations

import numpy as np

IS_STUB = True
FEATURE_DIM = 128


def extract_features(image: np.ndarray) -> np.ndarray:
    """[HÀM GIẢ] Nhận ảnh grayscale 128x128 đã tiền xử lý, trả về vector đặc trưng 1 chiều."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("Expected non-empty 2D grayscale image.")
    # TODO (Thành viên 3): Thay thế hàm giả dưới đây bằng thuật toán LBP thật.
    seed = int((np.sum(image, dtype=np.uint64) + 17) % (2**31 - 1))
    rng = np.random.default_rng(seed)
    vec = rng.random(FEATURE_DIM, dtype=np.float32)
    return (vec / (vec.sum() + 1e-8)).astype(np.float32).ravel()
