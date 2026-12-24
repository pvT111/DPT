"""Unit tests for Tài's core pipeline: fusion, search, and indexing."""

from __future__ import annotations

import numpy as np
import pytest

from src.features.edge import FEATURE_DIM as EDGE_DIM
from src.features.gabor import FEATURE_DIM as GABOR_DIM
from src.features.lbp import FEATURE_DIM as LBP_DIM
from src.retrieval.fusion import (
    compute_ranking_scores,
    fuse_distances,
    minmax_normalize,
    normalize_weights,
)
from src.retrieval.search import FeatureIndex, search_similar


def test_minmax_normalize_basic_and_constant():
    arr = np.array([10.0, 20.0, 30.0])
    assert np.allclose(minmax_normalize(arr), [0.0, 0.5, 1.0])

    const = np.array([5.0, 5.0, 5.0])
    assert np.allclose(minmax_normalize(const), 0.0)


def test_fusion_weights_and_combination():
    with pytest.raises(ValueError):
        normalize_weights(-0.1, 0.5, 0.6)
    with pytest.raises(ValueError):
        normalize_weights(0.0, 0.0, 0.0)

    a, b, c = normalize_weights(2.0, 1.0, 1.0)
    assert np.isclose(a + b + c, 1.0)
    assert np.isclose(a, 0.5)

    d1 = np.array([0.0, 10.0, 20.0])
    d2 = np.array([100.0, 200.0, 300.0])
    d3 = np.array([1.0, 2.0, 3.0])
    fused = fuse_distances(d1, d2, d3, alpha=1.0, beta=1.0, gamma=1.0)
    assert np.allclose(fused, [0.0, 0.5, 1.0], atol=1e-6)


def test_search_excludes_query_image_id_and_returns_top_k():
    rng = np.random.default_rng(12)
    index = FeatureIndex(
        edge_features=rng.random((5, EDGE_DIM), dtype=np.float32),
        lbp_features=rng.random((5, LBP_DIM), dtype=np.float32),
        gabor_features=rng.random((5, GABOR_DIM), dtype=np.float32),
        image_ids=np.array(["a_0", "a_1", "b_0", "b_1", "c_0"]),
        filepaths=np.array([f"dataset/corel-1k/{i}.jpg" for i in range(5)]),
        categories=np.array(["a", "a", "b", "b", "c"]),
    )
    query_img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    out = search_similar(query_img, index, mode="combined", top_k=4, exclude_image_id="a_0")
    returned_ids = [r["image_id"] for r in out["results"]]
    assert "a_0" not in returned_ids
    assert len(returned_ids) == 4


def test_single_mode_top1_similarity_not_forced_to_100_percent():
    rng = np.random.default_rng(99)
    index = FeatureIndex(
        edge_features=rng.random((3, EDGE_DIM), dtype=np.float32) + 0.5,
        lbp_features=rng.random((3, LBP_DIM), dtype=np.float32) + 0.5,
        gabor_features=rng.random((3, GABOR_DIM), dtype=np.float32) + 0.5,
        image_ids=np.array(["x_0", "x_1", "x_2"]),
        filepaths=np.array(["0.jpg", "1.jpg", "2.jpg"]),
        categories=np.array(["x", "x", "x"]),
    )
    query_img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    for mode in ("edge", "lbp", "gabor", "combined"):
        out = search_similar(query_img, index, mode=mode, top_k=3)
        top1 = out["results"][0]
        assert 0.0 < top1["similarity"] < 1.0


def test_similarity_decreases_monotonically_with_distance():
    rng = np.random.default_rng(7)
    index = FeatureIndex(
        edge_features=rng.random((12, EDGE_DIM), dtype=np.float32) + 0.1,
        lbp_features=rng.random((12, LBP_DIM), dtype=np.float32) + 0.1,
        gabor_features=rng.random((12, GABOR_DIM), dtype=np.float32) + 0.1,
        image_ids=np.array([f"img_{i}" for i in range(12)]),
        filepaths=np.array([f"{i}.jpg" for i in range(12)]),
        categories=np.array(["a"] * 12),
    )
    query_img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    for mode in ("edge", "lbp", "gabor", "combined"):
        out = search_similar(query_img, index, mode=mode, top_k=10)
        sims = [r["similarity"] for r in out["results"]]
        dists = [r["distance"] for r in out["results"]]
        assert dists == sorted(dists)
        assert sims == sorted(sims, reverse=True)


def test_compute_ranking_scores_validation():
    d = np.array([1.0, 2.0, 3.0])
    assert np.allclose(compute_ranking_scores("edge", d_edge=d), [0.0, 0.5, 1.0])
    with pytest.raises(ValueError):
        compute_ranking_scores("edge")
    with pytest.raises(ValueError):
        compute_ranking_scores("invalid", d_edge=d)
