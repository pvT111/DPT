"""TV4 – Đặc trưng kết cấu Gabor Wavelets đa tỉ lệ, đa hướng."""

import cv2
import numpy as np

IS_STUB = False
WAVELENGTHS = (4, 6, 8, 12)
N_ORIENTATIONS = 6
FEATURE_DIM = 2 * len(WAVELENGTHS) * N_ORIENTATIONS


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


def extract_features(image: np.ndarray) -> np.ndarray:
    """Nhận ảnh xám 128×128, trả 24 cặp (mean, std) của độ lớn đáp ứng."""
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

    features = np.empty(FEATURE_DIM, dtype=np.float32)
    for i, kernel in enumerate(_FILTER_BANK):
        response = cv2.filter2D(pixels, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
        magnitude = np.abs(response)
        features[2 * i] = magnitude.mean()
        features[2 * i + 1] = magnitude.std()

    norm = np.linalg.norm(features)
    if norm > 0:
        features /= norm
    return features
