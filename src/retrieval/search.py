"""Online CBIR search engine supporting single and combined feature modes."""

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
from src.retrieval.fusion import fuse_distances, minmax_normalize

VALID_MODES = ("edge", "lbp", "gabor", "combined")


@dataclass
class FeatureIndex:
    """In-memory container for precomputed Corel-1K feature matrices and metadata."""

    edge_features: np.ndarray
    lbp_features: np.ndarray
    gabor_features: np.ndarray
    image_ids: np.ndarray
    filepaths: np.ndarray
    categories: np.ndarray
    indexing_time_sec: float = 0.0

    @classmethod
    def load(cls, path: str | Path = DEFAULT_INDEX_PATH) -> "FeatureIndex":
        index_path = Path(path)
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Feature index not found at {index_path}. Run 'python -m src.build_index' first."
            )
        with np.load(index_path, allow_pickle=False) as data:
            indexing_time = (
                float(data["indexing_time_sec"][0]) if "indexing_time_sec" in data else 0.0
            )
            return cls(
                edge_features=data["edge_features"],
                lbp_features=data["lbp_features"],
                gabor_features=data["gabor_features"],
                image_ids=data["image_ids"],
                filepaths=data["filepaths"],
                categories=data["categories"],
                indexing_time_sec=indexing_time,
            )

    def __len__(self) -> int:
        return len(self.image_ids)


def _find_excluded_mask(
    index: FeatureIndex,
    exclude_image_id: str | None = None,
    exclude_filepath: str | None = None,
) -> np.ndarray:
    """Build boolean mask of candidate rows to keep (True = keep, False = exclude)."""
    keep = np.ones(len(index), dtype=bool)
    if exclude_image_id:
        keep &= index.image_ids != exclude_image_id
    if exclude_filepath:
        norm_target = Path(exclude_filepath).as_posix()
        fp_matches = np.array([Path(fp).as_posix() == norm_target for fp in index.filepaths])
        keep &= ~fp_matches
    return keep


def search_similar(
    query_source: ImageSource,
    index: FeatureIndex,
    mode: str = "combined",
    top_k: int = 10,
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    gabor_metric: str = "euclidean",
    exclude_image_id: str | None = None,
    exclude_filepath: str | None = None,
) -> dict[str, object]:
    """Retrieve Top-K most similar images for a query image."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid search mode '{mode}'. Expected one of {VALID_MODES}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    start = time.perf_counter()
    gray = preprocess_image(query_source)

    keep_mask = _find_excluded_mask(index, exclude_image_id, exclude_filepath)
    candidate_indices = np.flatnonzero(keep_mask)
    if candidate_indices.size == 0:
        raise RuntimeError("No candidate images remain after exclusion.")

    d_edge_norm = None
    d_lbp_norm = None
    d_gabor_norm = None

    if mode in ("edge", "combined"):
        q_edge = extract_edge(gray)
        d_edge = compute_distance_vector(
            q_edge, index.edge_features[candidate_indices], metric="chi_square"
        )
        d_edge_norm = minmax_normalize(d_edge)

    if mode in ("lbp", "combined"):
        q_lbp = extract_lbp(gray)
        d_lbp = compute_distance_vector(
            q_lbp, index.lbp_features[candidate_indices], metric="chi_square"
        )
        d_lbp_norm = minmax_normalize(d_lbp)

    if mode in ("gabor", "combined"):
        q_gabor = extract_gabor(gray)
        d_gabor = compute_distance_vector(
            q_gabor, index.gabor_features[candidate_indices], metric=gabor_metric
        )
        d_gabor_norm = minmax_normalize(d_gabor)

    if mode == "edge":
        final_scores = d_edge_norm
    elif mode == "lbp":
        final_scores = d_lbp_norm
    elif mode == "gabor":
        final_scores = d_gabor_norm
    else:
        final_scores = fuse_distances(
            d_edge,
            d_lbp,
            d_gabor,
            alpha=weights[0],
            beta=weights[1],
            gamma=weights[2],
        )

    k = min(top_k, candidate_indices.size)
    order = np.argsort(final_scores, kind="mergesort")[:k]

    results: list[dict[str, object]] = []
    for rank, pos in enumerate(order, start=1):
        orig_idx = int(candidate_indices[pos])
        dist_val = float(final_scores[pos])
        results.append(
            {
                "rank": rank,
                "image_id": str(index.image_ids[orig_idx]),
                "filepath": str(index.filepaths[orig_idx]),
                "category": str(index.categories[orig_idx]),
                "distance": dist_val,
                "similarity": max(0.0, 1.0 - dist_val),
                "edge_distance": float(d_edge_norm[pos]) if d_edge_norm is not None else None,
                "lbp_distance": float(d_lbp_norm[pos]) if d_lbp_norm is not None else None,
                "gabor_distance": float(d_gabor_norm[pos]) if d_gabor_norm is not None else None,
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
