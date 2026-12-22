"""[STUB - Thành viên 2] Module trích xuất đặc trưng hình dạng (Edge Detection).

Hướng dẫn cho Thành viên 2 (nhánh `feature/edge`):
1. Cài đặt phát hiện biên (Canny hoặc Sobel + hướng gradient) trên ảnh grayscale 128x128.
2. Xây dựng vector đặc trưng (histogram hướng biên hoặc mật độ biên theo lưới).
3. Chuẩn hóa vector (L1 hoặc L2) và trả về mảng 1D `np.float32`, không NaN/Inf, kích thước cố định.
4. Cập nhật `IS_STUB = False` và hoàn thiện `tests/test_edge.py`.
"""

from __future__ import annotations

import numpy as np

IS_STUB = True
FEATURE_DIM = 128


def extract_features(image: np.ndarray) -> np.ndarray:
    """[HÀM GIẢ] Nhận ảnh grayscale 128x128 đã tiền xử lý, trả về vector đặc trưng 1 chiều."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("Expected non-empty 2D grayscale image.")
    # TODO (Thành viên 2): Thay thế hàm giả dưới đây bằng thuật toán Edge thật.
    seed = int(np.sum(image, dtype=np.uint64) % (2**31 - 1))
    rng = np.random.default_rng(seed)
    vec = rng.random(FEATURE_DIM, dtype=np.float32)
    return (vec / (vec.sum() + 1e-8)).astype(np.float32).ravel()
