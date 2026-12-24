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
        self.assertEqual(vec.shape, (816,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.isfinite(vec).all())
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1, places=5)
        np.testing.assert_allclose(vec, gabor.extract_features(image), atol=1e-6)

    def test_constant(self):
        for value in (0, 127, 255):
            image = np.full((128, 128), value, dtype=np.uint8)
            np.testing.assert_array_equal(gabor.extract_features(image), np.zeros(816))

    def test_orientation_and_scale(self):
        for period in (4, 8, 12):
            for vertical, angle_index in ((True, 0), (False, 3)):
                with self.subTest(period=period, vertical=vertical):
                    vec = gabor.extract_features(stripes(period, vertical))
                    means = vec[:48].reshape(4, 6, 2)[:, :, 0]
                    # Đỉnh phản hồi phải khớp chu kỳ sọc và góc pháp tuyến (0° cho sọc dọc, 90° cho sọc ngang).
                    peak = np.unravel_index(means.argmax(), means.shape)
                    self.assertEqual(peak, (gabor.WAVELENGTHS.index(period), angle_index))

    def test_invalid_input(self):
        for image in (None, np.empty((0, 0)), np.zeros((128, 128, 3)),
                      np.zeros((64, 64)), np.full((128, 128), np.nan),
                      np.full((128, 128), np.inf)):
            with self.assertRaises(ValueError):
                gabor.extract_features(image)

    def test_grid_order_and_balance(self):
        image = np.zeros((128, 128), dtype=np.uint8)
        image[36:60, 68:92] = stripes(8)[:24, :24]
        vec = gabor.extract_features(image)
        for block in (vec[:48], vec[48:]):
            # Tích vô hướng của khối với chính nó là bình phương chuẩn L2, kỳ vọng bằng 1/2.
            self.assertAlmostEqual(float(block @ block), 0.5, places=5)
        # Bỏ 48 giá trị toàn ảnh, khôi phục 16 ô để kiểm tra vùng có sọc nằm đúng hàng 1, cột 2 (đếm từ 0).
        energy = np.linalg.norm(vec[48:].reshape(4, 4, 48), axis=2)
        self.assertEqual(np.unravel_index(energy.argmax(), energy.shape), (1, 2))

    def test_visualization_keeps_input(self):
        image = stripes(8).astype(np.uint8)
        original = image.copy()
        rgb = gabor.visualize_gabor(image)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(rgb.shape, (512, 512, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.any(rgb[:, :, 0] != rgb[:, :, 1]))

        rgb_from_float = gabor.visualize_gabor(stripes(8))
        self.assertEqual(rgb_from_float.dtype, np.uint8)

    def test_response_map(self):
        image = stripes(8).astype(np.uint8)
        peak = np.max(np.stack(list(gabor._magnitudes(image))), axis=0)
        result = gabor.gabor_response_map(image)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, image.shape)
        np.testing.assert_array_equal(result, np.rint(peak / peak.max() * 255))
        self.assertFalse(gabor.gabor_response_map(np.full_like(image, 127)).any())

    def test_speed(self):
        images = np.random.default_rng(4).integers(256, size=(20, 128, 128), dtype=np.uint8)
        gabor.extract_features(images[0])
        start = perf_counter()
        results = [gabor.extract_features(image) for image in images]
        elapsed = perf_counter() - start
        self.assertEqual(np.shape(results), (20, 816))
        print(f"Gabor: {elapsed:.3f} s / 20 images, {elapsed * 50:.2f} ms/image")


if __name__ == "__main__":
    unittest.main()
