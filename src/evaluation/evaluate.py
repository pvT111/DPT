"""Đánh giá định lượng toàn bộ hệ thống Corel-1K theo phương pháp Leave-one-out."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.build_index import DEFAULT_INDEX_PATH
from src.dataset_loader import PROJECT_ROOT
from src.evaluation.metrics import (
    average_precision,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)
from src.retrieval.distance import compute_distance_vector
from src.retrieval.fusion import (
    DEFAULT_TOP_K_OPTIONS,
    DEFAULT_WEIGHTS,
    SINGLE_MODE_METRICS,
    compute_ranking_scores,
)
from src.retrieval.search import VALID_MODES, FeatureIndex

CAC_MOC_K = DEFAULT_TOP_K_OPTIONS
TRONG_SO_MAC_DINH = DEFAULT_WEIGHTS
FILE_CSV = PROJECT_ROOT / "artifacts" / "eval_results.csv"
FILE_BIEU_DO = PROJECT_ROOT / "artifacts" / "eval_comparison.png"


def tinh_ma_tran_khoang_cach(
    dac_trung: np.ndarray,
    phep_do: str,
    ten_dac_trung: str,
) -> np.ndarray:
    """Tính ma trận khoảng cách đối xứng (N x N) giữa mọi cặp ảnh cho một loại đặc trưng."""
    # Khoảng cách (A, B) bằng (B, A) nên chỉ cần tính nửa trên ma trận
    so_anh = len(dac_trung)
    ma_tran = np.zeros((so_anh, so_anh), dtype=np.float64)
    bat_dau = time.perf_counter()

    for i in range(so_anh - 1):
        cac_kc = compute_distance_vector(dac_trung[i], dac_trung[i + 1 :], metric=phep_do)
        ma_tran[i, i + 1 :] = cac_kc
        ma_tran[i + 1 :, i] = cac_kc

        if (i + 1) % 200 == 0 or i == so_anh - 2:
            da_chay = time.perf_counter() - bat_dau
            print(f"  [{ten_dac_trung}] {i + 1}/{so_anh - 1} ảnh ({da_chay:.1f}s)")

    return ma_tran


def _lay_kho_dac_trung(index: FeatureIndex) -> dict[str, np.ndarray]:
    """Ánh xạ tên chế độ đơn lẻ sang ma trận đặc trưng tương ứng trong chỉ mục."""
    return {
        "edge": index.edge_features,
        "lbp": index.lbp_features,
        "gabor": index.gabor_features,
    }


def do_thoi_gian_truy_van(
    index: FeatureIndex,
    che_do: str,
    so_mau: int = 20,
    trong_so: tuple[float, float, float] = TRONG_SO_MAC_DINH,
) -> float:
    """Đo thời gian so khớp và xếp hạng trung bình (ms) trên các vector đã lập chỉ mục."""
    # Lưu ý: hàm này đo riêng bước so khớp + sắp xếp (không gồm bước đọc/tiền xử lý/trích xuất ảnh mới)
    so_anh = len(index)
    chi_so_mau = np.unique(np.linspace(0, so_anh - 1, min(so_mau, so_anh), dtype=int))
    kho_dac_trung = _lay_kho_dac_trung(index)
    tong_ms = 0.0

    for idx in chi_so_mau:
        la_anh_khac = np.ones(so_anh, dtype=bool)
        la_anh_khac[idx] = False

        t0 = time.perf_counter()
        if che_do in SINGLE_MODE_METRICS:
            feats = kho_dac_trung[che_do]
            raw_d = compute_distance_vector(feats[idx], feats[la_anh_khac], metric=SINGLE_MODE_METRICS[che_do])
            diem = compute_ranking_scores(che_do, **{f"d_{che_do}": raw_d})
        else:
            d_e = compute_distance_vector(
                index.edge_features[idx], index.edge_features[la_anh_khac], metric=SINGLE_MODE_METRICS["edge"]
            )
            d_l = compute_distance_vector(
                index.lbp_features[idx], index.lbp_features[la_anh_khac], metric=SINGLE_MODE_METRICS["lbp"]
            )
            d_g = compute_distance_vector(
                index.gabor_features[idx], index.gabor_features[la_anh_khac], metric=SINGLE_MODE_METRICS["gabor"]
            )
            diem = compute_ranking_scores("combined", d_edge=d_e, d_lbp=d_l, d_gabor=d_g, weights=trong_so)
        _ = np.argsort(diem)
        tong_ms += (time.perf_counter() - t0) * 1000.0

    return tong_ms / len(chi_so_mau)


def danh_gia_mot_che_do(
    index: FeatureIndex,
    che_do: str,
    kc_edge: np.ndarray,
    kc_lbp: np.ndarray,
    kc_gabor: np.ndarray,
    trong_so: tuple[float, float, float] = TRONG_SO_MAC_DINH,
) -> tuple[dict[str, object], dict[str, float]]:
    """Chạy đánh giá Leave-one-out cho 1 chế độ, trả về bảng chỉ số tổng hợp và mAP từng lớp."""
    so_anh = len(index)
    danh_muc = index.categories

    ds_dung_sai: list[np.ndarray] = []
    ds_tong_anh_dung: list[int] = []
    tong_p = {k: 0.0 for k in CAC_MOC_K}
    tong_r = {k: 0.0 for k in CAC_MOC_K}
    ap_theo_lop: dict[str, list[float]] = {}

    for i in range(so_anh):
        # Leave-one-out: loại chính ảnh truy vấn ra khỏi danh sách so sánh
        la_anh_khac = np.ones(so_anh, dtype=bool)
        la_anh_khac[i] = False

        diem = compute_ranking_scores(
            che_do,
            d_edge=kc_edge[i, la_anh_khac],
            d_lbp=kc_lbp[i, la_anh_khac],
            d_gabor=kc_gabor[i, la_anh_khac],
            weights=trong_so,
        )

        # Sắp xếp khoảng cách tăng dần (càng nhỏ càng giống)
        thu_tu_xep_hang = np.argsort(diem)
        lop_con_lai = danh_muc[la_anh_khac]
        lop_truy_van = str(danh_muc[i])
        anh_dung = lop_con_lai[thu_tu_xep_hang] == lop_truy_van
        tong_anh_dung = int(np.sum(lop_con_lai == lop_truy_van))

        for k in CAC_MOC_K:
            tong_p[k] += precision_at_k(anh_dung, k)
            tong_r[k] += recall_at_k(anh_dung, tong_anh_dung, k)

        ap = average_precision(anh_dung, tong_anh_dung)
        if lop_truy_van not in ap_theo_lop:
            ap_theo_lop[lop_truy_van] = []
        ap_theo_lop[lop_truy_van].append(ap)

        ds_dung_sai.append(anh_dung)
        ds_tong_anh_dung.append(tong_anh_dung)

    # Gom trung bình các chỉ số của chế độ này
    dong: dict[str, object] = {"mode": che_do}
    for k in CAC_MOC_K:
        dong[f"Precision@{k}"] = round(tong_p[k] / so_anh, 4)
    for k in CAC_MOC_K:
        dong[f"Recall@{k}"] = round(tong_r[k] / so_anh, 4)

    dong["mAP"] = round(mean_average_precision(ds_dung_sai, ds_tong_anh_dung), 4)
    dong["avg_query_time_ms"] = round(
        do_thoi_gian_truy_van(index, che_do, so_mau=20, trong_so=trong_so), 2
    )

    map_theo_lop: dict[str, float] = {}
    for lop in sorted(ap_theo_lop.keys()):
        ds_ap = ap_theo_lop[lop]
        map_theo_lop[lop] = sum(ds_ap) / len(ds_ap)

    return dong, map_theo_lop


def ve_bieu_do_so_sanh(bang_ket_qua: pd.DataFrame, duong_dan_luu: Path) -> None:
    """Vẽ biểu đồ cột so sánh Precision@5/10/20 và mAP giữa 4 chế độ."""
    cac_chi_so = ["Precision@5", "Precision@10", "Precision@20", "mAP"]
    cac_che_do = bang_ket_qua["mode"].tolist()
    x = np.arange(len(cac_che_do))
    do_rong = 0.2

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, chi_so in enumerate(cac_chi_so):
        gia_tri = bang_ket_qua[chi_so].to_numpy(dtype=float)
        do_lech = (i - (len(cac_chi_so) - 1) / 2.0) * do_rong
        cac_cot = ax.bar(x + do_lech, gia_tri, do_rong, label=chi_so)
        for cot in cac_cot:
            chieu_cao = cot.get_height()
            ax.annotate(
                f"{chieu_cao:.2f}",
                xy=(cot.get_x() + cot.get_width() / 2.0, chieu_cao),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title("So sánh hiệu năng truy xuất ảnh Corel-1K (Leave-one-out)", fontsize=12)
    ax.set_xlabel("Chế độ đặc trưng")
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_xticks(x)
    ax.set_xticklabels(cac_che_do)
    ax.set_ylim(0.0, min(1.05, float(bang_ket_qua[cac_chi_so].to_numpy().max()) + 0.12))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    duong_dan_luu.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan_luu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Chạy toàn bộ quy trình đánh giá và xuất bảng CSV + biểu đồ so sánh."""
    print(f"Đang nạp chỉ mục từ: {DEFAULT_INDEX_PATH}")
    index = FeatureIndex.load(DEFAULT_INDEX_PATH)
    print(
        f"Đã nạp {len(index)} ảnh "
        f"(Edge: {index.edge_features.shape[1]}, "
        f"LBP: {index.lbp_features.shape[1]}, "
        f"Gabor: {index.gabor_features.shape[1]})"
    )

    print("\n1/3 Tính ma trận khoảng cách đối xứng...")
    kc_edge = tinh_ma_tran_khoang_cach(index.edge_features, SINGLE_MODE_METRICS["edge"], "Edge")
    kc_lbp = tinh_ma_tran_khoang_cach(index.lbp_features, SINGLE_MODE_METRICS["lbp"], "LBP")
    kc_gabor = tinh_ma_tran_khoang_cach(index.gabor_features, SINGLE_MODE_METRICS["gabor"], "Gabor")

    print("\n2/3 Chạy đánh giá Leave-one-out cho 4 chế độ...")
    cac_dong = []
    map_ket_hop = {}
    for che_do in VALID_MODES:
        dong, map_theo_lop = danh_gia_mot_che_do(index, che_do, kc_edge, kc_lbp, kc_gabor)
        cac_dong.append(dong)
        if che_do == "combined":
            map_ket_hop = map_theo_lop

    bang_ket_qua = pd.DataFrame(cac_dong)
    FILE_CSV.parent.mkdir(parents=True, exist_ok=True)
    bang_ket_qua.to_csv(FILE_CSV, index=False, encoding="utf-8-sig")

    print("\n3/3 Vẽ biểu đồ so sánh...")
    ve_bieu_do_so_sanh(bang_ket_qua, FILE_BIEU_DO)

    print("\n=== BẢNG KẾT QUẢ TỔNG HỢP ===")
    print(bang_ket_qua.to_string(index=False))

    print("\n=== mAP THEO TỪNG LỚP (CHẾ ĐỘ COMBINED) ===")
    for lop, diem in map_ket_hop.items():
        print(f"  {lop:<15}: {diem:.4f}")

    print(f"\nĐã lưu CSV: {FILE_CSV}")
    print(f"Đã lưu biểu đồ: {FILE_BIEU_DO}")


if __name__ == "__main__":
    main()
