"""Kiểm thử TV4 bằng ảnh tổng hợp, chạy được với unittest và pytest."""

import unittest
from time import perf_counter

import numpy as np

from src.features import gabor


def stripes(period, vertical=True):
    x = np.arange(128)
    row = 128 + 100 * np.cos(2 * np.pi * x / period)
    image = np.tile(row, (128, 1)).astype(np.float32)
    return image if vertical else image.T


class TestGabor(unittest.TestCase):
    def test_bank(self):
        self.assertFalse(gabor.IS_STUB)
        self.assertEqual(len(gabor._FILTER_BANK), 24)
        for kernel in gabor._FILTER_BANK:
            self.assertAlmostEqual(float(kernel.mean()), 0, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(kernel)), 1, places=5)

    def test_contract(self):
        image = np.random.default_rng(2).integers(256, size=(128, 128), dtype=np.uint8)
        vec = gabor.extract_features(image)
        self.assertEqual(vec.shape, (48,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.isfinite(vec).all())
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1, places=5)
        np.testing.assert_allclose(vec, gabor.extract_features(image), atol=1e-6)

    def test_constant(self):
        for value in (0, 127, 255):
            image = np.full((128, 128), value, dtype=np.uint8)
            np.testing.assert_array_equal(gabor.extract_features(image), np.zeros(48))

    def test_orientation_and_scale(self):
        for period in (4, 8, 12):
            for vertical, angle_index in ((True, 0), (False, 3)):
                with self.subTest(period=period, vertical=vertical):
                    vec = gabor.extract_features(stripes(period, vertical))
                    means = vec.reshape(4, 6, 2)[:, :, 0]
                    peak = np.unravel_index(means.argmax(), means.shape)
                    self.assertEqual(peak, (gabor.WAVELENGTHS.index(period), angle_index))

    def test_invalid_input(self):
        for image in (None, np.empty((0, 0)), np.zeros((128, 128, 3)),
                      np.zeros((64, 64)), np.full((128, 128), np.nan),
                      np.full((128, 128), np.inf)):
            with self.assertRaises(ValueError):
                gabor.extract_features(image)

    def test_speed(self):
        images = np.random.default_rng(4).integers(256, size=(20, 128, 128), dtype=np.uint8)
        gabor.extract_features(images[0])
        start = perf_counter()
        results = [gabor.extract_features(image) for image in images]
        elapsed = perf_counter() - start
        self.assertEqual(np.shape(results), (20, 48))
        print(f"Gabor: {elapsed:.3f} s / 20 images, {elapsed * 50:.2f} ms/image")


if __name__ == "__main__":
    unittest.main()
