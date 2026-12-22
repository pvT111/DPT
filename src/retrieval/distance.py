"""[STUB - Thành viên 5] Module tính khoảng cách giữa vector truy vấn và CSDL.

Hướng dẫn cho Thành viên 5 (nhánh `feature/distance-eval`):
1. Cài đặt `chi_square_distance` (dùng cho Edge, LBP).
2. Cài đặt `euclidean_distance` và `cosine_distance` (dùng cho Gabor).
3. Đảm bảo chạy nhanh theo dạng vector hóa (NumPy) trên ma trận (N, D).
4. Cập nhật `IS_STUB = False` và viết unit test kiểm tra phép đo khoảng cách.
"""

from __future__ import annotations

import numpy as np

IS_STUB = True


def _align_shapes(query: np.ndarray, database: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    q = np.asarray(query, dtype=np.float64).ravel()
    db = np.asarray(database, dtype=np.float64)
    if db.ndim == 1:
        if db.shape[0] != q.shape[0]:
            raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {db.shape[0]}")
        return q, db[np.newaxis, :], True
    if db.ndim == 2:
        if db.shape[1] != q.shape[0]:
            raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {db.shape[1]}")
        return q, db, False
    raise ValueError(f"Expected 1D or 2D array, got {db.ndim}D.")


def chi_square_distance(query: np.ndarray, database: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """[HÀM GIẢ] TODO (Thành viên 5): Cài đặt công thức Chi-square Distance."""
    q, db, single = _align_shapes(query, database)
    dist = np.linalg.norm(db - q, axis=1)
    return dist[0] if single else dist


def euclidean_distance(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """[HÀM GIẢ] TODO (Thành viên 5): Cài đặt công thức Euclidean Distance."""
    q, db, single = _align_shapes(query, database)
    dist = np.linalg.norm(db - q, axis=1)
    return dist[0] if single else dist


def cosine_distance(query: np.ndarray, database: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """[HÀM GIẢ] TODO (Thành viên 5): Cài đặt công thức Cosine Distance."""
    q, db, single = _align_shapes(query, database)
    dist = np.linalg.norm(db - q, axis=1)
    return dist[0] if single else dist


def compute_distance_vector(
    query: np.ndarray,
    database: np.ndarray,
    metric: str = "chi_square",
) -> np.ndarray:
    """Điều phối hàm tính khoảng cách theo tên phép đo."""
    if metric == "chi_square":
        return chi_square_distance(query, database)
    if metric == "euclidean":
        return euclidean_distance(query, database)
    if metric == "cosine":
        return cosine_distance(query, database)
    raise ValueError(f"Unknown metric: {metric}")
