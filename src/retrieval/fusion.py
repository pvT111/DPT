"""Chuẩn hóa khoảng cách Min-Max và kết hợp 3 đặc trưng theo trọng số."""

from __future__ import annotations

import numpy as np

# Ánh xạ cố định phép đo khoảng cách cho từng đặc trưng đơn lẻ
SINGLE_MODE_METRICS: dict[str, str] = {
    "edge": "chi_square",
    "lbp": "chi_square",
    "gabor": "euclidean",
}
DEFAULT_WEIGHTS: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
DEFAULT_TOP_K_OPTIONS: tuple[int, ...] = (5, 10, 20)


def minmax_normalize(distances: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Đưa vector khoảng cách về đoạn [0, 1]: D_norm = (D - min) / (max - min + eps)."""
    d = np.asarray(distances, dtype=np.float64).ravel()
    if d.size == 0:
        return d
    d_min, d_max = float(np.min(d)), float(np.max(d))
    if d_max - d_min <= eps:
        return np.zeros_like(d)
    return (d - d_min) / (d_max - d_min + eps)


def normalize_weights(alpha: float, beta: float, gamma: float) -> tuple[float, float, float]:
    """Đảm bảo 3 trọng số không âm và có tổng bằng 1."""
    if alpha < 0 or beta < 0 or gamma < 0:
        raise ValueError("Trọng số không được âm.")
    total = float(alpha + beta + gamma)
    if total <= 1e-12:
        raise ValueError("Tổng 3 trọng số phải lớn hơn 0.")
    return (float(alpha) / total, float(beta) / total, float(gamma) / total)


def fuse_distances(
    d_edge: np.ndarray,
    d_lbp: np.ndarray,
    d_gabor: np.ndarray,
    alpha: float = 1.0 / 3.0,
    beta: float = 1.0 / 3.0,
    gamma: float = 1.0 / 3.0,
) -> np.ndarray:
    """Chuẩn hóa Min-Max từng vector khoảng cách rồi tính tổng có trọng số."""
    a, b, c = normalize_weights(alpha, beta, gamma)
    d_edge_norm = minmax_normalize(d_edge)
    d_lbp_norm = minmax_normalize(d_lbp)
    d_gabor_norm = minmax_normalize(d_gabor)
    return (a * d_edge_norm) + (b * d_lbp_norm) + (c * d_gabor_norm)


def compute_ranking_scores(
    mode: str,
    d_edge: np.ndarray | None = None,
    d_lbp: np.ndarray | None = None,
    d_gabor: np.ndarray | None = None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Tính vector điểm khoảng cách chuẩn hóa dùng để xếp hạng cho 1 trong 4 chế độ."""
    if mode in SINGLE_MODE_METRICS:
        raw_map = {"edge": d_edge, "lbp": d_lbp, "gabor": d_gabor}
        raw = raw_map[mode]
        if raw is None:
            raise ValueError(f"Thiếu vector khoảng cách cho chế độ '{mode}'.")
        return minmax_normalize(raw)
    if mode == "combined":
        if d_edge is None or d_lbp is None or d_gabor is None:
            raise ValueError("Chế độ 'combined' cần đủ cả d_edge, d_lbp và d_gabor.")
        alpha, beta, gamma = weights
        return fuse_distances(d_edge, d_lbp, d_gabor, alpha=alpha, beta=beta, gamma=gamma)
    raise ValueError(f"Chế độ '{mode}' không hợp lệ.")
