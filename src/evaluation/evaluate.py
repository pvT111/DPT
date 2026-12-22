"""[TODO - Thành viên 5] Chương trình đánh giá định lượng trên Corel-1K.

Hướng dẫn cho Thành viên 5 (nhánh `feature/distance-eval`):
1. Nạp `artifacts/features.npz` thông qua `FeatureIndex.load()`.
2. Triển khai cơ chế Leave-one-out (hoặc chia 20% tập truy vấn) trên 1.000 ảnh Corel-1K.
3. Đo `Precision@K` (K in {5, 10, 20}), `Recall@K`, `mAP` và thời gian truy vấn trung bình
   cho 4 chế độ: `edge`, `lbp`, `gabor`, `combined`.
4. Xuất bảng số liệu và biểu đồ so sánh vào thư mục `artifacts/`.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Thành viên 5 cần cài đặt chương trình đánh giá evaluate.py")


if __name__ == "__main__":
    main()
