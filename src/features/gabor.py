"""TV4 – Đặc trưng kết cấu Gabor Wavelets đa tỉ lệ, đa hướng."""

import cv2
import numpy as np

IS_STUB = False
WAVELENGTHS = (4, 6, 8, 12)
N_ORIENTATIONS = 6
GRID_SIZE = 4
GLOBAL_DIM = 2 * len(WAVELENGTHS) * N_ORIENTATIONS
FEATURE_DIM = GLOBAL_DIM * (1 + GRID_SIZE ** 2)


def _build_filter_bank():
    """Tạo một lần, theo thứ tự bước sóng trước, góc sau."""
    kernels = []
    for wavelength in WAVELENGTHS:
        sigma = 0.5 * wavelength
        size = 2 * int(3 * sigma) + 1
        for index in range(N_ORIENTATIONS):
            theta = index * np.pi / N_ORIENTATIONS
            kernel = cv2.getGaborKernel(
                (size, size), sigma, theta, wavelength, 1.0, 0.0, ktype=cv2.CV_32F
            )
            # Loại thành phần DC và cân bằng năng lượng giữa các kích thước.
            kernel -= kernel.mean()
            kernel /= np.linalg.norm(kernel)
            kernel.setflags(write=False)
            kernels.append(kernel)
    return tuple(kernels)


_FILTER_BANK = _build_filter_bank()


def _magnitudes(image: np.ndarray):
    """Dùng chung 24 bản đồ phản hồi cho trích xuất và minh họa."""
    if not isinstance(image, np.ndarray) or image.shape != (128, 128):
        raise ValueError("Expected a 128x128 grayscale image.")
    if image.dtype.kind not in "uif" or not np.isfinite(image).all():
        raise ValueError("Expected finite real pixel values.")

    # Co thang trước khi lọc để tránh tràn và giảm sai số trên nền phẳng.
    pixels = image.astype(np.float64)
    scale = np.max(np.abs(pixels))
    if scale:
        pixels /= scale
    pixels -= pixels.mean()
    pixels = pixels.astype(np.float32)

    for kernel in _FILTER_BANK:
        response = cv2.filter2D(pixels, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
        yield np.abs(response)


def visualize_gabor(image: np.ndarray) -> np.ndarray:
    """Vẽ hướng vân trội trên ảnh xám uint8 chuẩn, trả ảnh RGB."""
    canvas = cv2.cvtColor(cv2.resize(image, (512, 512)), cv2.COLOR_GRAY2RGB)
    # Gộp đáp ứng của từng hướng theo ô 8×8 và lấy trung bình các bước sóng.
    cells = np.stack([m.reshape(16, 8, 16, 8).mean(axis=(1, 3)) for m in _magnitudes(image)])
    scores = cells.reshape(len(WAVELENGTHS), N_ORIENTATIONS, 16, 16).mean(axis=0)
    ranked = np.sort(scores, axis=0)
    gap = ranked[-1] - ranked[-2]
    for pos in np.argsort(gap.ravel())[-64:]:
        y, x = divmod(int(pos), 16)
        if gap[y, x] <= 1e-6:
            continue
        j = int(scores[:, y, x].argmax())
        # Hướng vân vuông góc với pháp tuyến theta của kernel.
        theta = j * np.pi / N_ORIENTATIONS
        dx, dy = round(-14 * np.sin(theta)), round(14 * np.cos(theta))
        cx, cy = 32 * x + 16, 32 * y + 16
        color = {0: (64, 245, 255), 3: (255, 103, 177)}.get(j, (255, 202, 80))
        for rgb, width in (((0, 0, 0), 6), (color, 3)):
            cv2.line(canvas, (cx-dx, cy-dy), (cx+dx, cy+dy), rgb, width, cv2.LINE_AA)
    return canvas


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def extract_features(image: np.ndarray) -> np.ndarray:
    """Ghép 48 giá trị toàn ảnh với 16 × 48 giá trị theo vùng, trọng số 50/50."""
    global_stats = np.empty(GLOBAL_DIM, dtype=np.float32)
    local_stats = np.empty((GRID_SIZE, GRID_SIZE, GLOBAL_DIM), dtype=np.float32)
    for i, magnitude in enumerate(_magnitudes(image)):
        # Lọc trên toàn ảnh trước khi chia ô để tránh tạo biên giả.
        side = magnitude.shape[0] // GRID_SIZE
        cells = magnitude.reshape(GRID_SIZE, side, GRID_SIZE, side)
        global_stats[2*i:2*i+2] = magnitude.mean(), magnitude.std()
        local_stats[:, :, 2*i] = cells.mean(axis=(1, 3))
        local_stats[:, :, 2*i+1] = cells.std(axis=(1, 3))

    # Hai khối đóng góp đều vào bình phương khoảng cách Euclidean.
    return _unit(np.concatenate((_unit(global_stats), _unit(local_stats.ravel()))))
