"""Unit tests for the Edge module's initial Canny implementation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.features.edge import (
    FEATURE_DIM,
    GLOBAL_ORIENTATION_FEATURE_DIM,
    compute_edge_map,
    compute_global_edge_histogram,
    compute_gradient_orientation_histogram,
    compute_sobel_gradients,
    compute_spatial_edge_density,
    extract_features,
    gaussian_blur,
    ORIENTATION_HISTOGRAM_BINS,
    SPATIAL_DENSITY_FEATURE_DIM,
    SPATIAL_ORIENTATION_FEATURE_DIM,
    SPATIAL_GRID_SIZE,
    visualize_edges,
)


def test_edge_feature_contract():
    img = np.random.default_rng(0).integers(0, 256, size=(128, 128), dtype=np.uint8)
    vec = extract_features(img)
    assert vec.ndim == 1
    assert vec.dtype == np.float32
    assert vec.size == FEATURE_DIM == 152
    assert np.all(np.isfinite(vec))
    assert np.all(vec >= 0)
    assert vec.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("value", [0, 127, 255])
def test_extract_features_returns_zero_vector_for_uniform_images(value):
    img = np.full((128, 128), value, dtype=np.uint8)
    vec = extract_features(img)
    assert vec.shape == (FEATURE_DIM,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert not np.any(vec)


def test_extract_features_combines_normalized_spatial_and_global_groups():
    img = np.zeros((128, 128), dtype=np.uint8)
    img[32:96, 60:68] = 255
    img[60:68, 32:96] = 255
    vec = extract_features(img)
    spatial_end = SPATIAL_ORIENTATION_FEATURE_DIM
    density_end = spatial_end + SPATIAL_DENSITY_FEATURE_DIM
    spatial_histogram = vec[:spatial_end]
    density = vec[spatial_end:density_end]
    global_histogram = vec[density_end:]

    assert vec.shape == (FEATURE_DIM,)
    assert FEATURE_DIM == (
        SPATIAL_ORIENTATION_FEATURE_DIM
        + SPATIAL_DENSITY_FEATURE_DIM
        + GLOBAL_ORIENTATION_FEATURE_DIM
    )
    assert global_histogram.shape == (ORIENTATION_HISTOGRAM_BINS,)
    assert np.all(np.isfinite(vec))
    assert np.all(vec >= 0)
    assert spatial_histogram.sum() == pytest.approx(1.0 / 3.0)
    assert density.sum() == pytest.approx(1.0 / 3.0)
    assert global_histogram.sum() == pytest.approx(1.0 / 3.0)
    assert np.count_nonzero(global_histogram) >= 2


def test_extract_features_has_fixed_size_and_is_deterministic():
    rng = np.random.default_rng(42)
    first = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    second = np.indices((128, 128)).sum(axis=0).astype(np.uint8) % 2 * 255
    first_vec = extract_features(first)
    second_vec = extract_features(second)

    assert first_vec.shape == second_vec.shape == (FEATURE_DIM,)
    assert np.array_equal(first_vec, extract_features(first))
    assert np.array_equal(second_vec, extract_features(second))


def test_visualize_edges_returns_report_image_without_mutating_input():
    image = np.zeros((128, 128), dtype=np.uint8)
    image[32:96, 60:68] = 255
    original = image.copy()
    report = visualize_edges(image)

    assert report.shape == (2 * (256 + 34), 3 * 256, 3)
    assert report.dtype == np.uint8
    assert np.array_equal(image, original)


def test_visualize_edges_saves_report_to_requested_path(tmp_path):
    image = np.zeros((128, 128), dtype=np.uint8)
    image[32:96, 60:68] = 255
    output_path = tmp_path / "visualizations" / "edge_report.png"
    report = visualize_edges(image, save_path=output_path)
    saved = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

    assert output_path.is_file()
    assert saved is not None
    assert saved.shape == report.shape
    assert np.array_equal(cv2.cvtColor(saved, cv2.COLOR_BGR2RGB), report)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (None, TypeError),
        (np.zeros((128, 128), dtype=np.float32), TypeError),
        (np.zeros((128, 128, 3), dtype=np.uint8), ValueError),
        (np.zeros((64, 64), dtype=np.uint8), ValueError),
    ],
)
def test_visualize_edges_rejects_invalid_input(image, error):
    with pytest.raises(error):
        visualize_edges(image)


def test_visualize_edges_rejects_unsupported_save_extension(tmp_path):
    image = np.zeros((128, 128), dtype=np.uint8)
    with pytest.raises(ValueError, match="supported image extension"):
        visualize_edges(image, save_path=tmp_path / "report.unsupported")


def test_gaussian_blur_preserves_shape_and_smooths_noise():
    img = np.indices((128, 128)).sum(axis=0).astype(np.uint8) % 2 * 255
    blurred = gaussian_blur(img)
    assert blurred.shape == img.shape
    assert blurred.dtype == np.uint8
    assert blurred.std() < img.std()


@pytest.mark.parametrize("value", [0, 255])
def test_canny_returns_no_edges_for_uniform_images(value):
    img = np.full((128, 128), value, dtype=np.uint8)
    edge_map = compute_edge_map(img)
    assert edge_map.shape == img.shape
    assert edge_map.dtype == np.uint8
    assert not np.any(edge_map)


def test_canny_detects_clear_square_boundary():
    img = np.zeros((128, 128), dtype=np.uint8)
    img[32:96, 32:96] = 255
    edge_map = compute_edge_map(img)
    assert np.count_nonzero(edge_map) > 0
    assert set(np.unique(edge_map)).issubset({0, 255})


@pytest.mark.parametrize(
    ("edge_axis", "expected_orientation"),
    [("horizontal", np.pi / 2), ("vertical", 0.0)],
)
def test_sobel_gradient_detects_edge_orientation(edge_axis, expected_orientation):
    img = np.zeros((128, 128), dtype=np.uint8)
    if edge_axis == "horizontal":
        img[64:, :] = 255
    else:
        img[:, 64:] = 255

    dx, dy, magnitude, orientation = compute_sobel_gradients(img)
    assert dx.shape == dy.shape == magnitude.shape == orientation.shape == img.shape
    assert all(
        values.dtype == np.float32
        for values in (dx, dy, magnitude, orientation)
    )
    assert all(
        np.all(np.isfinite(values))
        for values in (dx, dy, magnitude, orientation)
    )
    assert magnitude[64, 64] > 0
    assert orientation[64, 64] == pytest.approx(expected_orientation, abs=0.05)


def test_sobel_gradients_are_zero_for_uniform_image():
    img = np.full((128, 128), 127, dtype=np.uint8)
    dx, dy, magnitude, orientation = compute_sobel_gradients(img)
    for values in (dx, dy, magnitude, orientation):
        assert values.shape == img.shape
        assert values.dtype == np.float32
        assert np.all(np.isfinite(values))
        assert not np.any(values)


@pytest.mark.parametrize("value", [0, 127, 255])
def test_orientation_histogram_is_zero_for_images_without_gradient(value):
    img = np.full((128, 128), value, dtype=np.uint8)
    _, _, magnitude, orientation = compute_sobel_gradients(img)
    histogram = compute_gradient_orientation_histogram(magnitude, orientation)
    assert histogram.shape == (ORIENTATION_HISTOGRAM_BINS,)
    assert histogram.dtype == np.float32
    assert np.all(np.isfinite(histogram))
    assert not np.any(histogram)


@pytest.mark.parametrize(
    ("edge_axis", "expected_bin"),
    [("vertical", 0), ("horizontal", ORIENTATION_HISTOGRAM_BINS // 2)],
)
def test_orientation_histogram_distinguishes_edge_directions(edge_axis, expected_bin):
    img = np.zeros((128, 128), dtype=np.uint8)
    if edge_axis == "horizontal":
        img[64:, :] = 255
    else:
        img[:, 64:] = 255

    _, _, magnitude, orientation = compute_sobel_gradients(img)
    histogram = compute_gradient_orientation_histogram(magnitude, orientation)
    assert histogram.shape == (ORIENTATION_HISTOGRAM_BINS,)
    assert histogram.dtype == np.float32
    assert np.all(histogram >= 0)
    assert np.all(np.isfinite(histogram))
    assert histogram.sum() == pytest.approx(1.0)
    assert histogram[expected_bin] == pytest.approx(1.0)


def test_orientation_histogram_rejects_mismatched_gradient_shapes():
    magnitude = np.ones((128, 128), dtype=np.float32)
    orientation = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="same shape"):
        compute_gradient_orientation_histogram(magnitude, orientation)


@pytest.mark.parametrize("value", [0, 127, 255])
def test_global_edge_histogram_is_zero_without_gradient(value):
    img = np.full((128, 128), value, dtype=np.uint8)
    histogram = compute_global_edge_histogram(img)
    assert histogram.shape == (ORIENTATION_HISTOGRAM_BINS,)
    assert histogram.dtype == np.float32
    assert np.all(np.isfinite(histogram))
    assert not np.any(histogram)


@pytest.mark.parametrize(
    ("edge_axis", "expected_bin"),
    [("vertical", 0), ("horizontal", ORIENTATION_HISTOGRAM_BINS // 2)],
)
def test_global_edge_histogram_is_normalized_and_directional(edge_axis, expected_bin):
    img = np.zeros((128, 128), dtype=np.uint8)
    if edge_axis == "horizontal":
        img[64:, :] = 255
    else:
        img[:, 64:] = 255

    histogram = compute_global_edge_histogram(img)
    assert histogram.shape == (ORIENTATION_HISTOGRAM_BINS,)
    assert histogram.dtype == np.float32
    assert np.all(np.isfinite(histogram))
    assert np.all(histogram >= 0)
    assert histogram.sum() == pytest.approx(1.0)
    assert histogram[expected_bin] == pytest.approx(1.0)


def test_spatial_edge_density_is_zero_for_image_without_edges():
    img = np.zeros((128, 128), dtype=np.uint8)
    density = compute_spatial_edge_density(img)
    assert density.shape == (SPATIAL_GRID_SIZE**2,)
    assert density.dtype == np.float32
    assert not np.any(density)


def test_spatial_edge_density_matches_canny_pixel_ratio():
    img = np.zeros((128, 128), dtype=np.uint8)
    img[8:24, 8:24] = 255
    edge_map = compute_edge_map(img)
    density = compute_spatial_edge_density(img)
    cell_size = 128 // SPATIAL_GRID_SIZE
    expected_top_left = np.count_nonzero(edge_map[:cell_size, :cell_size]) / cell_size**2

    assert density.shape == (16,)
    assert density.dtype == np.float32
    assert density[0] == pytest.approx(expected_top_left)
    assert density[0] > 0
    assert np.all(density[1:] == 0)
    assert np.all((density >= 0) & (density <= 1))
    assert np.all(np.isfinite(density))


def test_extract_features_preserves_multiple_spatial_edge_regions():
    img = np.zeros((128, 128), dtype=np.uint8)
    for top, left in ((8, 8), (8, 40), (72, 8), (72, 40)):
        img[top : top + 16, left : left + 16] = 255

    density = compute_spatial_edge_density(img)
    features = extract_features(img)

    assert np.count_nonzero(density) >= 4
    assert np.all((density >= 0) & (density <= 1))
    assert features.shape == (FEATURE_DIM,)
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))
    assert np.all(features >= 0)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (None, TypeError),
        (np.zeros((128, 128), dtype=np.float32), TypeError),
        (np.zeros((128, 128, 3), dtype=np.uint8), ValueError),
        (np.zeros((64, 64), dtype=np.uint8), ValueError),
        (np.zeros((0, 0), dtype=np.uint8), ValueError),
    ],
)
@pytest.mark.parametrize("operation", [gaussian_blur, compute_edge_map])
def test_edge_detection_rejects_invalid_images(image, error, operation):
    with pytest.raises(error):
        operation(image)
