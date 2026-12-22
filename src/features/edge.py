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


def extract_features(image: np.ndarray) -> np.ndarray:
    """Temporary feature-extraction stub until the feature commits are complete."""
    _validate_image(image)
    seed = int(np.sum(image, dtype=np.uint64) % (2**31 - 1))
    rng = np.random.default_rng(seed)
    vec = rng.random(FEATURE_DIM, dtype=np.float32)
    return (vec / (vec.sum() + 1e-8)).astype(np.float32).ravel()
