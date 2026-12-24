"""Các hàm tính khoảng cách giữa vector truy vấn và cơ sở dữ liệu (viết tường minh theo công thức)."""

from __future__ import annotations

import math

import numpy as np

IS_STUB = False


def _chuan_hoa_dau_vao(
    query: np.ndarray | list[float],
    database: np.ndarray | list[float] | list[list[float]],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Đưa query về vector 1D và database về ma trận 2D (N x D), kiểm tra khớp số chiều."""
    q = np.asarray(query, dtype=np.float64).ravel()
    db = np.asarray(database, dtype=np.float64)

    # Nếu database chỉ có 1 ảnh (1 chiều), đổi thành mảng 2 chiều có 1 dòng
    if db.ndim == 1:
        if db.shape[0] != q.shape[0]:
            raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {db.shape[0]}")
        return q, db[np.newaxis, :], True

    if db.ndim == 2:
        if db.shape[1] != q.shape[0]:
            raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {db.shape[1]}")
        return q, db, False

    raise ValueError(f"Expected 1D or 2D array, got {db.ndim}D.")


def chi_square_distance(
    query: np.ndarray | list[float],
    database: np.ndarray | list[float] | list[list[float]],
    eps: float = 1e-10,
) -> float | np.ndarray:
    """Khoảng cách Chi-square: sum((q_i - db_i)^2 / (q_i + db_i + eps)), dùng cho histogram Edge và LBP."""
    q, db, chi_mot_anh = _chuan_hoa_dau_vao(query, database)
    q_list = q.tolist()
    db_list = db.tolist()
    ket_qua: list[float] = []

    for anh_db in db_list:
        tong = 0.0
        for i in range(len(q_list)):
            tu_so = (q_list[i] - anh_db[i]) ** 2
            mau_so = q_list[i] + anh_db[i] + eps
            if abs(mau_so) < eps:
                continue
            tong = tong + (tu_so / mau_so)
        ket_qua.append(tong)

    mang_kq = np.array(ket_qua, dtype=np.float64)
    return float(mang_kq[0]) if chi_mot_anh else mang_kq


def euclidean_distance(
    query: np.ndarray | list[float],
    database: np.ndarray | list[float] | list[list[float]],
) -> float | np.ndarray:
    """Khoảng cách Euclid (L2): sqrt(sum((q_i - db_i)^2)), dùng cho vector Gabor."""
    q, db, chi_mot_anh = _chuan_hoa_dau_vao(query, database)
    q_list = q.tolist()
    db_list = db.tolist()
    ket_qua: list[float] = []

    for anh_db in db_list:
        tong_binh_phuong = 0.0
        for i in range(len(q_list)):
            hieu = q_list[i] - anh_db[i]
            tong_binh_phuong = tong_binh_phuong + (hieu ** 2)
        ket_qua.append(math.sqrt(tong_binh_phuong))

    mang_kq = np.array(ket_qua, dtype=np.float64)
    return float(mang_kq[0]) if chi_mot_anh else mang_kq


def cosine_distance(
    query: np.ndarray | list[float],
    database: np.ndarray | list[float] | list[list[float]],
    eps: float = 1e-10,
) -> float | np.ndarray:
    """Khoảng cách Cosine: 1 - (q . db) / (||q|| * ||db||), nằm trong [0, 2]."""
    q, db, chi_mot_anh = _chuan_hoa_dau_vao(query, database)
    q_list = q.tolist()
    db_list = db.tolist()
    ket_qua: list[float] = []

    for anh_db in db_list:
        tich_vo_huong = 0.0
        do_dai_q = 0.0
        do_dai_db = 0.0

        for i in range(len(q_list)):
            tich_vo_huong = tich_vo_huong + (q_list[i] * anh_db[i])
            do_dai_q = do_dai_q + (q_list[i] ** 2)
            do_dai_db = do_dai_db + (anh_db[i] ** 2)

        mau_so = math.sqrt(do_dai_q) * math.sqrt(do_dai_db)
        if mau_so < eps:
            ket_qua.append(1.0)
            continue

        do_tuong_dong = tich_vo_huong / mau_so
        # Kẹp trong [-1, 1] tránh sai số số thực khi 2 vector giống hệt nhau
        if do_tuong_dong > 1.0:
            do_tuong_dong = 1.0
        elif do_tuong_dong < -1.0:
            do_tuong_dong = -1.0

        ket_qua.append(1.0 - do_tuong_dong)

    mang_kq = np.array(ket_qua, dtype=np.float64)
    return float(mang_kq[0]) if chi_mot_anh else mang_kq


def compute_distance_vector(
    query: np.ndarray | list[float],
    database: np.ndarray | list[float] | list[list[float]],
    metric: str = "chi_square",
) -> float | np.ndarray:
    """Hàm điều phối tính khoảng cách theo tên phép đo ('chi_square', 'euclidean', 'cosine')."""
    if metric == "chi_square":
        return chi_square_distance(query, database)
    if metric == "euclidean":
        return euclidean_distance(query, database)
    if metric == "cosine":
        return cosine_distance(query, database)
    raise ValueError(f"Unknown metric: {metric}")
