"""Module trích xuất đặc trưng kết cấu cục bộ (Local Binary Patterns - LBP).

Thành viên 3 (nhánh `feature/lbp`):
- Sử dụng Uniform LBP với P = 8 điểm lân cận, bán kính R = 1.
- Chia lưới không gian 4x4 trên ảnh grayscale 128x128 để giữ thông tin phân bố cục bộ.
- Tạo histogram 10 bins/ô (tổng 160 chiều) và chuẩn hóa L1 để tương thích Chi-square Distance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.feature import local_binary_pattern

from src.preprocessing import TARGET_SIZE

IS_STUB = False

LBP_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"
LBP_BINS = LBP_POINTS + 2  # 10 bins cho uniform LBP với P = 8
GRID_ROWS = 4
GRID_COLS = 4
FEATURE_DIM = GRID_ROWS * GRID_COLS * LBP_BINS  # 160


def _validate_grayscale_image(image: np.ndarray) -> np.ndarray:
    """Kiểm tra và chuẩn hóa ảnh đầu vào về mảng 2D hữu hạn."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("Expected non-empty 2D grayscale image.")
    if not np.all(np.isfinite(image)):
        raise ValueError("Input image contains NaN or Inf values.")
    return image


def compute_lbp_map(
    image: np.ndarray,
    points: int = LBP_POINTS,
    radius: int = LBP_RADIUS,
    method: str = LBP_METHOD,
) -> np.ndarray:
    """Tính bản đồ mã LBP 2D cho ảnh grayscale."""
    valid_img = _validate_grayscale_image(image)
    lbp_map = local_binary_pattern(valid_img, P=points, R=radius, method=method)
    return lbp_map.astype(np.float32)


def extract_features(image: np.ndarray) -> np.ndarray:
    """Nhận ảnh grayscale 128x128 đã tiền xử lý, trả về vector đặc trưng LBP 1 chiều."""
    valid_img = _validate_grayscale_image(image)
    if valid_img.shape != TARGET_SIZE:
        raise ValueError(f"Expected a {TARGET_SIZE[0]}x{TARGET_SIZE[1]} grayscale image.")
    lbp_map = compute_lbp_map(valid_img)
    height, width = lbp_map.shape

    row_edges = np.linspace(0, height, GRID_ROWS + 1, dtype=int)
    col_edges = np.linspace(0, width, GRID_COLS + 1, dtype=int)

    histograms: list[np.ndarray] = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = lbp_map[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            hist, _ = np.histogram(
                patch.ravel(),
                bins=LBP_BINS,
                range=(0, LBP_BINS),
            )
            histograms.append(hist.astype(np.float32))

    feature_vector = np.concatenate(histograms).astype(np.float32)
    total = float(feature_vector.sum())
    if total > 0.0:
        feature_vector /= total
    return feature_vector.ravel()


def save_lbp_visualization(image: np.ndarray, output_path: str | Path) -> Path:
    """Xuất ảnh minh họa gồm ảnh gốc, bản đồ LBP và histogram đặc trưng."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_img = _validate_grayscale_image(image)
    lbp_map = compute_lbp_map(valid_img)
    features = extract_features(valid_img)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(valid_img, cmap="gray")
    axes[0].set_title("Grayscale Input")
    axes[0].axis("off")

    axes[1].imshow(lbp_map, cmap="gray")
    axes[1].set_title(f"LBP Map (P={LBP_POINTS}, R={LBP_RADIUS})")
    axes[1].axis("off")

    axes[2].bar(np.arange(features.size), features, width=1.0)
    axes[2].set_title(f"LBP Histogram ({FEATURE_DIM}D, L1-norm)")
    axes[2].set_xlabel("Bin")
    axes[2].set_ylabel("Weight")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
