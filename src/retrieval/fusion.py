"""Chuẩn hóa khoảng cách Min-Max và kết hợp 3 đặc trưng theo trọng số."""

from __future__ import annotations

import numpy as np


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
