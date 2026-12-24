"""Các chỉ số đánh giá chất lượng truy xuất ảnh: Precision@K, Recall@K, AP và mAP."""

from __future__ import annotations

from typing import Sequence


def _dem_anh_dung_top_k(relevant: Sequence[bool], k: int) -> int:
    """Đếm số ảnh đúng (cùng lớp) trong K kết quả đầu tiên."""
    top_k = relevant[:k]
    so_anh_dung = 0
    for la_anh_dung in top_k:
        if bool(la_anh_dung):
            so_anh_dung += 1
    return so_anh_dung


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    """Precision@K = (Số ảnh đúng trong Top-K) / K."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    if len(relevant) == 0:
        return 0.0

    so_anh_dung = _dem_anh_dung_top_k(relevant, k)
    return float(so_anh_dung / k)


def recall_at_k(relevant: Sequence[bool], total_relevant: int, k: int) -> float:
    """Recall@K = (Số ảnh đúng trong Top-K) / (Tổng số ảnh cùng lớp trong kho)."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    if total_relevant <= 0 or len(relevant) == 0:
        return 0.0

    so_anh_dung = _dem_anh_dung_top_k(relevant, k)
    return float(so_anh_dung / total_relevant)


def average_precision(relevant: Sequence[bool], total_relevant: int | None = None) -> float:
    """AP = (1 / R) * sum(Precision@i * rel_i) với R là tổng số ảnh cùng lớp."""
    if len(relevant) == 0:
        return 0.0

    # Nếu chưa truyền tổng số ảnh đúng thì tự đếm trong danh sách
    if total_relevant is None:
        total_relevant = 0
        for la_anh_dung in relevant:
            if bool(la_anh_dung):
                total_relevant += 1

    if total_relevant <= 0:
        return 0.0

    so_anh_dung_tich_luy = 0
    tong_precision = 0.0

    for i in range(len(relevant)):
        vi_tri = i + 1  # Thứ hạng bắt đầu từ 1
        if bool(relevant[i]):
            so_anh_dung_tich_luy += 1
            precision_tai_vi_tri = so_anh_dung_tich_luy / vi_tri
            tong_precision += precision_tai_vi_tri

    return float(tong_precision / total_relevant)


def mean_average_precision(
    relevant_lists: Sequence[Sequence[bool]],
    total_relevant_list: Sequence[int] | None = None,
) -> float:
    """mAP = trung bình cộng Average Precision trên toàn bộ các truy vấn."""
    if len(relevant_lists) == 0:
        return 0.0

    if total_relevant_list is not None and len(total_relevant_list) != len(relevant_lists):
        raise ValueError("Độ dài relevant_lists và total_relevant_list phải bằng nhau")

    tong_ap = 0.0
    for i in range(len(relevant_lists)):
        if total_relevant_list is not None:
            ap = average_precision(relevant_lists[i], total_relevant_list[i])
        else:
            ap = average_precision(relevant_lists[i])
        tong_ap += ap

    # Trung bình cộng AP của toàn bộ câu truy vấn
    return float(tong_ap / len(relevant_lists))
