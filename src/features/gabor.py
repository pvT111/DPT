"""[STUB - Thành viên 4] Module trích xuất đặc trưng kết cấu đa hướng (Gabor Wavelets).

Hướng dẫn cho Thành viên 4 (nhánh `feature/gabor`):
1. Khởi tạo ngân hàng bộ lọc Gabor (ví dụ 4 tần số x 6 hướng = 24 bộ lọc).
2. Dùng `cv2.getGaborKernel` và `cv2.filter2D` để tối ưu tốc độ trên 1.000 ảnh.
3. Tính trung bình (mu) và độ lệch chuẩn (sigma) từ đáp ứng lọc, ghép và chuẩn hóa vector.
4. Trả về mảng 1D `np.float32`, không NaN/Inf, kích thước cố định.
5. Cập nhật `IS_STUB = False` và hoàn thiện `tests/test_gabor.py`.
"""

from __future__ import annotations

import numpy as np

IS_STUB = True
FEATURE_DIM = 48


def extract_features(image: np.ndarray) -> np.ndarray:
    """[HÀM GIẢ] Nhận ảnh grayscale 128x128 đã tiền xử lý, trả về vector đặc trưng 1 chiều."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("Expected non-empty 2D grayscale image.")
    # TODO (Thành viên 4): Thay thế hàm giả dưới đây bằng thuật toán Gabor thật.
    seed = int((np.sum(image, dtype=np.uint64) + 31) % (2**31 - 1))
    rng = np.random.default_rng(seed)
    vec = rng.random(FEATURE_DIM, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / (norm + 1e-8)).astype(np.float32).ravel()
