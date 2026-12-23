import numpy as np
import pytest

from src.evaluation.metrics import (
    average_precision,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k():
    rel = [True, False, True, False]
    assert precision_at_k(rel, 2) == pytest.approx(0.5)
    assert precision_at_k(rel, 4) == pytest.approx(0.5)
    assert precision_at_k(np.array(rel), 1) == pytest.approx(1.0)
    assert precision_at_k([], 5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        precision_at_k(rel, 0)


def test_recall_at_k():
    # Thứ tự tham số: (relevant, total_relevant, k)
    rel = [True, False, True, False]
    assert recall_at_k(rel, 4, 2) == pytest.approx(0.25)
    assert recall_at_k(rel, 2, 4) == pytest.approx(1.0)
    assert recall_at_k(rel, 0, 5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        recall_at_k(rel, 4, 0)


def test_average_precision():
    rel = [True, False, True, False]
    assert average_precision(rel, total_relevant=2) == pytest.approx(5.0 / 6.0)
    assert average_precision(rel) == pytest.approx(5.0 / 6.0)
    assert average_precision([False, False]) == pytest.approx(0.0)
    assert average_precision([], total_relevant=5) == pytest.approx(0.0)


def test_mean_average_precision():
    rel_lists = [[True, False], [False, True]]
    assert mean_average_precision(rel_lists, [1, 1]) == pytest.approx(0.75)
    assert mean_average_precision(rel_lists) == pytest.approx(0.75)
    assert mean_average_precision([]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        mean_average_precision(rel_lists, [1])