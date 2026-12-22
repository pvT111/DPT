"""Multi-feature distance normalization and weighted fusion (Tài - Nhóm trưởng)."""

from __future__ import annotations

import numpy as np


def minmax_normalize(distances: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D distance vector to [0, 1] using Min-Max scaling."""
    arr = np.asarray(distances, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    d_min = float(np.min(arr))
    d_max = float(np.max(arr))
    span = d_max - d_min
    if span <= eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - d_min) / (span + eps)


def normalize_weights(
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[float, float, float]:
    """Validate non-negative weights and normalize them to sum to 1.0."""
    if alpha < 0 or beta < 0 or gamma < 0:
        raise ValueError("Fusion weights must be non-negative.")
    total = float(alpha + beta + gamma)
    if total <= 1e-12:
        raise ValueError("At least one fusion weight must be strictly positive.")
    return (float(alpha) / total, float(beta) / total, float(gamma) / total)


def fuse_distances(
    d_edge: np.ndarray,
    d_lbp: np.ndarray,
    d_gabor: np.ndarray,
    alpha: float = 1.0 / 3.0,
    beta: float = 1.0 / 3.0,
    gamma: float = 1.0 / 3.0,
) -> np.ndarray:
    """Min-Max normalize each modality distance vector and combine by weighted sum."""
    e = np.asarray(d_edge, dtype=np.float64).ravel()
    l = np.asarray(d_lbp, dtype=np.float64).ravel()
    g = np.asarray(d_gabor, dtype=np.float64).ravel()
    if not (e.shape == l.shape == g.shape):
        raise ValueError(
            f"Distance vectors must have identical shape, got {e.shape}, {l.shape}, {g.shape}"
        )
    a, b, c = normalize_weights(alpha, beta, gamma)
    e_norm = minmax_normalize(e)
    l_norm = minmax_normalize(l)
    g_norm = minmax_normalize(g)
    return (a * e_norm) + (b * l_norm) + (c * g_norm)
