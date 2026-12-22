"""[TODO - Thành viên 5] Module tính chỉ số đánh giá CBIR: Precision@K, Recall@K, mAP.

Hướng dẫn cho Thành viên 5 (nhánh `feature/distance-eval`):
Cài đặt đầy đủ các hàm bên dưới theo đúng chữ ký để `evaluate.py` sử dụng.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def precision_at_k(relevant: Sequence[bool] | np.ndarray, k: int) -> float:
    """TODO (Thành viên 5): Tính Precision@K trên danh sách kết quả đã xếp hạng."""
    raise NotImplementedError("Thành viên 5 cần cài đặt precision_at_k")


def recall_at_k(
    relevant: Sequence[bool] | np.ndarray,
    total_relevant: int,
    k: int,
) -> float:
    """TODO (Thành viên 5): Tính Recall@K trên danh sách kết quả đã xếp hạng."""
    raise NotImplementedError("Thành viên 5 cần cài đặt recall_at_k")


def average_precision(
    relevant: Sequence[bool] | np.ndarray,
    total_relevant: int | None = None,
) -> float:
    """TODO (Thành viên 5): Tính Average Precision (AP) cho 1 truy vấn."""
    raise NotImplementedError("Thành viên 5 cần cài đặt average_precision")


def mean_average_precision(
    relevant_lists: Sequence[Sequence[bool] | np.ndarray],
    total_relevant_list: Sequence[int] | None = None,
) -> float:
    """TODO (Thành viên 5): Tính Mean Average Precision (mAP) trên toàn tập truy vấn."""
    raise NotImplementedError("Thành viên 5 cần cài đặt mean_average_precision")
