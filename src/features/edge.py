"""Edge detection helpers for grayscale images."""

from __future__ import annotations

import cv2
import numpy as np

IS_STUB = True
FEATURE_DIM = 128
IMAGE_SHAPE = (128, 128)
GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA = 1.0
CANNY_THRESHOLD_1 = 50
CANNY_THRESHOLD_2 = 150
ORIENTATION_HISTOGRAM_BINS = 8
SPATIAL_GRID_SIZE = 4


def _validate_image(image: np.ndarray) -> None:
    """Validate the preprocessed grayscale image expected by this module."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")
    if image.ndim != 2 or image.shape != IMAGE_SHAPE:
        raise ValueError(f"image must be a grayscale array with shape {IMAGE_SHAPE}.")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype np.uint8.")


def gaussian_blur(image: np.ndarray) -> np.ndarray:
    """Apply a 5x5 Gaussian blur with sigma=1 to a preprocessed grayscale image."""
    _validate_image(image)
    return cv2.GaussianBlur(image, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)


def compute_edge_map(image: np.ndarray) -> np.ndarray:
    """Smooth the image and return its binary Canny edge map."""
    blurred = gaussian_blur(image)
    return cv2.Canny(blurred, CANNY_THRESHOLD_1, CANNY_THRESHOLD_2)


def compute_sobel_gradients(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Sobel dx, dy, magnitude, and orientation in radians."""
    blurred = gaussian_blur(image)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(dx, dy)
    orientation = np.arctan2(dy, dx).astype(np.float32)
    return dx, dy, magnitude, orientation


def compute_gradient_orientation_histogram(
    magnitude: np.ndarray,
    orientation: np.ndarray,
) -> np.ndarray:
    """Return an L1-normalized 8-bin histogram of unsigned gradient angles."""
    if not isinstance(magnitude, np.ndarray) or not isinstance(orientation, np.ndarray):
        raise TypeError("magnitude and orientation must be NumPy arrays.")
    if (
        magnitude.ndim != 2
        or orientation.ndim != 2
        or magnitude.size == 0
        or orientation.size == 0
    ):
        raise ValueError("magnitude and orientation must be non-empty 2D arrays.")
    if magnitude.shape != orientation.shape:
        raise ValueError("magnitude and orientation must have the same shape.")
    if not np.issubdtype(magnitude.dtype, np.floating) or not np.issubdtype(
        orientation.dtype, np.floating
    ):
        raise TypeError("magnitude and orientation must have floating-point dtypes.")
    if not np.all(np.isfinite(magnitude)) or not np.all(np.isfinite(orientation)):
        raise ValueError("magnitude and orientation must contain only finite values.")
    if np.any(magnitude < 0):
        raise ValueError("magnitude values must be non-negative.")

    max_magnitude = float(np.max(magnitude))
    if max_magnitude == 0.0:
        return np.zeros(ORIENTATION_HISTOGRAM_BINS, dtype=np.float32)

    unsigned_orientation = np.mod(orientation, np.pi)
    histogram, _ = np.histogram(
        unsigned_orientation,
        bins=ORIENTATION_HISTOGRAM_BINS,
        range=(0.0, np.pi),
        weights=magnitude.astype(np.float64) / max_magnitude,
    )
    histogram /= histogram.sum()
    return histogram.astype(np.float32)


def compute_global_edge_histogram(image: np.ndarray) -> np.ndarray:
    """Compute the global 8-bin edge-orientation histogram for a grayscale image."""
    _, _, magnitude, orientation = compute_sobel_gradients(image)
    return compute_gradient_orientation_histogram(magnitude, orientation)


def compute_spatial_edge_density(image: np.ndarray) -> np.ndarray:
    """Return Canny edge-pixel densities in row-major order over a 4x4 grid."""
    edge_map = compute_edge_map(image)
    cell_height = IMAGE_SHAPE[0] // SPATIAL_GRID_SIZE
    cell_width = IMAGE_SHAPE[1] // SPATIAL_GRID_SIZE
    grid = (SPATIAL_GRID_SIZE, cell_height, SPATIAL_GRID_SIZE, cell_width)
    cells = (edge_map != 0).reshape(grid)
    return cells.mean(axis=(1, 3), dtype=np.float32).ravel()


def extract_features(image: np.ndarray) -> np.ndarray:
    """Temporary feature-extraction stub until the feature commits are complete."""
    _validate_image(image)
    seed = int(np.sum(image, dtype=np.uint64) % (2**31 - 1))
    rng = np.random.default_rng(seed)
    vec = rng.random(FEATURE_DIM, dtype=np.float32)
    return (vec / (vec.sum() + 1e-8)).astype(np.float32).ravel()
