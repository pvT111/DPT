"""Edge detection helpers for grayscale images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import TARGET_SIZE

IMAGE_SHAPE = TARGET_SIZE
GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA = 1.0
CANNY_THRESHOLD_1 = 50
CANNY_THRESHOLD_2 = 150
ORIENTATION_HISTOGRAM_BINS = 8
SPATIAL_GRID_SIZE = 4
SPATIAL_ORIENTATION_FEATURE_DIM = SPATIAL_GRID_SIZE**2 * ORIENTATION_HISTOGRAM_BINS
SPATIAL_DENSITY_FEATURE_DIM = SPATIAL_GRID_SIZE**2
GLOBAL_ORIENTATION_FEATURE_DIM = ORIENTATION_HISTOGRAM_BINS
FEATURE_DIM = (
    SPATIAL_ORIENTATION_FEATURE_DIM
    + SPATIAL_DENSITY_FEATURE_DIM
    + GLOBAL_ORIENTATION_FEATURE_DIM
)
IS_STUB = False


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


def _sobel_from_blurred(
    blurred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel dx, dy, magnitude, and orientation from an already-blurred image."""
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(dx, dy)
    orientation = np.arctan2(dy, dx).astype(np.float32)
    return dx, dy, magnitude, orientation


def compute_sobel_gradients(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Sobel dx, dy, magnitude, and orientation in radians."""
    blurred = gaussian_blur(image)
    return _sobel_from_blurred(blurred)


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


def _spatial_edge_density_from_map(edge_map: np.ndarray) -> np.ndarray:
    cell_height = IMAGE_SHAPE[0] // SPATIAL_GRID_SIZE
    cell_width = IMAGE_SHAPE[1] // SPATIAL_GRID_SIZE
    grid = (SPATIAL_GRID_SIZE, cell_height, SPATIAL_GRID_SIZE, cell_width)
    cells = (edge_map != 0).reshape(grid)
    return cells.mean(axis=(1, 3), dtype=np.float32).ravel()


def compute_spatial_edge_density(image: np.ndarray) -> np.ndarray:
    """Return Canny edge-pixel densities in row-major order over a 4x4 grid."""
    return _spatial_edge_density_from_map(compute_edge_map(image))


def extract_features(image: np.ndarray) -> np.ndarray:
    """Extract a normalized 152D shape descriptor from a grayscale image."""
    blurred = gaussian_blur(image)
    _, _, magnitude, orientation = _sobel_from_blurred(blurred)

    cell_height = IMAGE_SHAPE[0] // SPATIAL_GRID_SIZE
    cell_width = IMAGE_SHAPE[1] // SPATIAL_GRID_SIZE
    grid_shape = (SPATIAL_GRID_SIZE, cell_height, SPATIAL_GRID_SIZE, cell_width)
    magnitude_cells = magnitude.reshape(grid_shape)
    orientation_cells = orientation.reshape(grid_shape)
    cell_magnitudes = magnitude_cells.sum(axis=(1, 3), dtype=np.float64)
    total_magnitude = float(cell_magnitudes.sum())

    spatial_histograms = np.zeros(
        (SPATIAL_GRID_SIZE, SPATIAL_GRID_SIZE, ORIENTATION_HISTOGRAM_BINS),
        dtype=np.float32,
    )
    if total_magnitude > 0.0:
        for row in range(SPATIAL_GRID_SIZE):
            for col in range(SPATIAL_GRID_SIZE):
                cell_histogram = compute_gradient_orientation_histogram(
                    magnitude_cells[row, :, col, :],
                    orientation_cells[row, :, col, :],
                )
                spatial_histograms[row, col] = (
                    cell_histogram * (cell_magnitudes[row, col] / total_magnitude)
                )
    spatial_histogram = spatial_histograms.ravel()

    edge_map = cv2.Canny(blurred, CANNY_THRESHOLD_1, CANNY_THRESHOLD_2)
    density = _spatial_edge_density_from_map(edge_map)
    density_total = float(density.sum())
    if density_total > 0.0:
        density = density / density_total

    global_histogram = compute_gradient_orientation_histogram(magnitude, orientation)
    group_weight = np.float32(1.0 / 3.0)
    feature_vector = np.concatenate(
        (
            spatial_histogram * group_weight,
            density * group_weight,
            global_histogram * group_weight,
        )
    ).astype(np.float32)
    total = float(feature_vector.sum())
    if total > 0.0:
        feature_vector /= total
    return feature_vector


def _scale_to_uint8(values: np.ndarray) -> np.ndarray:
    """Scale a non-negative 2D array to [0, 255] uint8 for heatmap rendering."""
    max_val = float(np.max(values))
    if max_val <= 0.0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values / max_val * 255.0, 0, 255).astype(np.uint8)


def visualize_edges(
    image: np.ndarray,
    save_path: str | Path | None = None,
) -> np.ndarray:
    """Create an RGB report image of grayscale, blur, Canny, Sobel, and density."""
    _validate_image(image)
    if save_path is not None:
        destination = Path(save_path)
        extension = destination.suffix.lower()
        if extension not in {".png", ".jpg", ".jpeg", ".bmp"}:
            raise ValueError("save_path must use a supported image extension.")
    else:
        destination = None

    blurred = gaussian_blur(image)
    edge_map = cv2.Canny(blurred, CANNY_THRESHOLD_1, CANNY_THRESHOLD_2)
    _, _, magnitude, orientation = _sobel_from_blurred(blurred)
    density = _spatial_edge_density_from_map(edge_map)

    magnitude_display = _scale_to_uint8(magnitude)
    magnitude_color = cv2.applyColorMap(magnitude_display, cv2.COLORMAP_INFERNO)

    orientation_hue = (
        np.mod(orientation, np.pi) * (180.0 / np.pi)
    ).astype(np.uint8)
    orientation_saturation = np.where(magnitude > 0, 255, 0).astype(np.uint8)
    orientation_color = cv2.cvtColor(
        np.stack(
            (orientation_hue, orientation_saturation, magnitude_display),
            axis=-1,
        ),
        cv2.COLOR_HSV2BGR,
    )

    density_cells = density.reshape(SPATIAL_GRID_SIZE, SPATIAL_GRID_SIZE)
    density_display = _scale_to_uint8(density_cells)
    density_display = cv2.resize(
        density_display,
        (IMAGE_SHAPE[1], IMAGE_SHAPE[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    density_color = cv2.applyColorMap(density_display, cv2.COLORMAP_INFERNO)
    cell_height = IMAGE_SHAPE[0] // SPATIAL_GRID_SIZE
    cell_width = IMAGE_SHAPE[1] // SPATIAL_GRID_SIZE
    for row in range(SPATIAL_GRID_SIZE):
        for col in range(SPATIAL_GRID_SIZE):
            x = col * cell_width + 3
            y = row * cell_height + 13
            cv2.putText(
                density_color,
                f"{density_cells[row, col]:.2f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    for position in range(cell_width, IMAGE_SHAPE[1], cell_width):
        cv2.line(
            density_color,
            (position, 0),
            (position, IMAGE_SHAPE[0] - 1),
            (255, 255, 255),
            1,
        )
    for position in range(cell_height, IMAGE_SHAPE[0], cell_height):
        cv2.line(
            density_color,
            (0, position),
            (IMAGE_SHAPE[1] - 1, position),
            (255, 255, 255),
            1,
        )

    panels = (
        ("Grayscale Input", cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)),
        ("Gaussian Blur", cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)),
        ("Canny Edge Map", cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)),
        ("Gradient Magnitude", magnitude_color),
        ("Gradient Orientation", orientation_color),
        ("Spatial Edge Density (4x4)", density_color),
    )
    scale = 2
    panel_width = IMAGE_SHAPE[1] * scale
    panel_height = IMAGE_SHAPE[0] * scale
    title_height = 34
    columns = 3
    rows = 2
    report_bgr = np.full(
        (rows * (panel_height + title_height), columns * panel_width, 3),
        245,
        dtype=np.uint8,
    )
    for index, (title, panel) in enumerate(panels):
        row, col = divmod(index, columns)
        x0 = col * panel_width
        y0 = row * (panel_height + title_height)
        cv2.putText(
            report_bgr,
            title,
            (x0 + 8, y0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        panel = cv2.resize(
            panel,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST,
        )
        report_bgr[
            y0 + title_height : y0 + title_height + panel_height,
            x0 : x0 + panel_width,
        ] = panel

    report_rgb = cv2.cvtColor(report_bgr, cv2.COLOR_BGR2RGB)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(destination.suffix.lower(), report_bgr)
        if not success:
            raise OSError(f"Could not encode visualization as {destination.suffix}.")
        encoded.tofile(str(destination))
    return report_rgb
