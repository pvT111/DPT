import numpy as np
import pytest

from src.retrieval.distance import (
    IS_STUB,
    chi_square_distance,
    compute_distance_vector,
    cosine_distance,
    euclidean_distance,
)


def test_distance_is_not_stub():
    assert IS_STUB is False


def test_chi_square_distance_basic_and_zero():
    q = np.array([1.0, 2.0, 0.0])
    assert chi_square_distance(q, q) == pytest.approx(0.0)
    assert chi_square_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(2.0)
    assert chi_square_distance(np.zeros(4), np.zeros(4)) == pytest.approx(0.0)


def test_euclidean_distance_1d_and_2d():
    q = np.array([0.0, 0.0])
    assert euclidean_distance(q, np.array([3.0, 4.0])) == pytest.approx(5.0)
    db = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    dists = euclidean_distance(q, db)
    assert dists.shape == (3,)
    assert np.allclose(dists, [0.0, 5.0, 10.0])


def test_cosine_distance_cases():
    assert cosine_distance(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(0.0)
    assert cosine_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    assert cosine_distance(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(2.0)
    assert cosine_distance(np.zeros(3), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_dimension_mismatch_and_dispatcher():
    q = np.array([1.0, 2.0])
    db = np.array([[1.0, 2.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        euclidean_distance(q, np.array([1.0, 2.0, 3.0]))
    assert compute_distance_vector(q, db, "chi_square").shape == (2,)
    assert compute_distance_vector(q, db, "euclidean").shape == (2,)
    assert compute_distance_vector(q, db, "cosine").shape == (2,)
    with pytest.raises(ValueError):
        compute_distance_vector(q, db, "unknown")