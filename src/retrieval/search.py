"""Bộ máy tìm kiếm ảnh tương tự (Retrieval - Online) và xếp hạng Top-K."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.build_index import DEFAULT_INDEX_PATH
from src.features.edge import extract_features as extract_edge
from src.features.gabor import extract_features as extract_gabor
from src.features.lbp import extract_features as extract_lbp
from src.preprocessing import ImageSource, preprocess_image
from src.retrieval.distance import compute_distance_vector
from src.retrieval.fusion import fuse_distances, minmax_normalize, normalize_weights

VALID_MODES = ("edge", "lbp", "gabor", "combined")


@dataclass
class FeatureIndex:
    """Lưu dữ liệu vector đặc trưng và metadata đọc từ artifacts/features.npz."""

    edge_features: np.ndarray
    lbp_features: np.ndarray
    gabor_features: np.ndarray
    image_ids: np.ndarray
    filepaths: np.ndarray
    categories: np.ndarray

    @classmethod
    def load(cls, path: str | Path = DEFAULT_INDEX_PATH) -> "FeatureIndex":
        index_path = Path(path)
        if not index_path.is_file():
            raise FileNotFoundError(f"Chưa có file chỉ mục {index_path}. Chạy 'python -m src.build_index' trước.")
        with np.load(index_path, allow_pickle=False) as data:
            return cls(
                edge_features=data["edge_features"],
                lbp_features=data["lbp_features"],
                gabor_features=data["gabor_features"],
                image_ids=data["image_ids"],
                filepaths=data["filepaths"],
                categories=data["categories"],
            )

    def __len__(self) -> int:
        return len(self.image_ids)


def _raw_to_similarity(raw_distances: np.ndarray) -> np.ndarray:
    """Quy đổi khoảng cách thô sang độ tương đồng (0, 1], tránh bị ép 100% bởi Min-Max."""
    return 1.0 / (1.0 + np.maximum(0.0, np.asarray(raw_distances, dtype=np.float64)))


def search_similar(
    query_source: ImageSource,
    index: FeatureIndex,
    mode: str = "combined",
    top_k: int = 10,
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    exclude_image_id: str | None = None,
) -> dict[str, object]:
    """Tiền xử lý ảnh truy vấn, tính khoảng cách và trả về Top-K ảnh giống nhất."""
    if mode not in VALID_MODES:
        raise ValueError(f"Chế độ '{mode}' không hợp lệ. Chọn trong {VALID_MODES}.")
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0.")

    start = time.perf_counter()
    gray = preprocess_image(query_source)

    # Loại chính ảnh truy vấn nếu ảnh nằm trong tập dữ liệu
    if exclude_image_id:
        cand_idx = np.flatnonzero(index.image_ids != exclude_image_id)
    else:
        cand_idx = np.arange(len(index))

    # Tính khoảng cách chuẩn hóa để xếp hạng và độ tương đồng từ khoảng cách thô
    if mode == "edge":
        d_edge = compute_distance_vector(extract_edge(gray), index.edge_features[cand_idx], metric="chi_square")
        scores = minmax_normalize(d_edge)
        similarities = _raw_to_similarity(d_edge)
    elif mode == "lbp":
        d_lbp = compute_distance_vector(extract_lbp(gray), index.lbp_features[cand_idx], metric="chi_square")
        scores = minmax_normalize(d_lbp)
        similarities = _raw_to_similarity(d_lbp)
    elif mode == "gabor":
        d_gabor = compute_distance_vector(extract_gabor(gray), index.gabor_features[cand_idx], metric="euclidean")
        scores = minmax_normalize(d_gabor)
        similarities = _raw_to_similarity(d_gabor)
    else:
        a, b, c = normalize_weights(*weights)
        d_edge = compute_distance_vector(extract_edge(gray), index.edge_features[cand_idx], metric="chi_square")
        d_lbp = compute_distance_vector(extract_lbp(gray), index.lbp_features[cand_idx], metric="chi_square")
        d_gabor = compute_distance_vector(extract_gabor(gray), index.gabor_features[cand_idx], metric="euclidean")
        scores = fuse_distances(d_edge, d_lbp, d_gabor, alpha=a, beta=b, gamma=c)
        similarities = (
            a * _raw_to_similarity(d_edge)
            + b * _raw_to_similarity(d_lbp)
            + c * _raw_to_similarity(d_gabor)
        )

    # Sắp xếp tăng dần theo khoảng cách và lấy Top-K
    k = min(top_k, len(cand_idx))
    top_positions = np.argsort(scores)[:k]

    results = []
    for rank, pos in enumerate(top_positions, start=1):
        orig_i = int(cand_idx[pos])
        results.append(
            {
                "rank": rank,
                "image_id": str(index.image_ids[orig_i]),
                "filepath": str(index.filepaths[orig_i]),
                "category": str(index.categories[orig_i]),
                "distance": float(scores[pos]),
                "similarity": float(similarities[pos]),
            }
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "mode": mode,
        "top_k": k,
        "query_time_ms": elapsed_ms,
        "preprocessed_image": gray,
        "results": results,
    }
