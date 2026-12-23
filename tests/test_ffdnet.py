"""Contract + reference tests for native-scale FFDNet, without network access."""
from pathlib import Path
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

import ffdnet


class FFDNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'nasa-astronaut.png'
        bgr = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR)
        cls.clean = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)

    def test_zero_is_exact_copy_no_model_required(self):
        with mock.patch.object(ffdnet, '_load_net', side_effect=AssertionError):
            result = ffdnet.ffdnet_rgb(self.clean, 0)
        np.testing.assert_array_equal(result, self.clean)
        self.assertFalse(np.shares_memory(result, self.clean))

    def test_shape_range_and_invalid_arguments(self):
        rng = np.random.default_rng(13)
        for h, w in ((1, 1), (1, 19), (2, 4), (3, 5), (6, 7), (31, 29), (48, 64)):
            rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            expected = rgb.copy()
            out = ffdnet.ffdnet_rgb(rgb, .55)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.shape, rgb.shape)
            np.testing.assert_array_equal(rgb, expected)
        for invalid in (-.01, 1.01, float('nan')):
            with self.assertRaises(ValueError):
                ffdnet.ffdnet_rgb(self.clean, invalid)
        for invalid in (self.clean[..., 0], self.clean.astype(np.float32)):
            with self.assertRaises(ValueError):
                ffdnet.ffdnet_rgb(invalid, .5)

    def test_awgn_recovery_native_grid(self):
        clean = self.clean[139:335, 120:355]
        noise = np.random.default_rng(42).normal(0, 15, clean.shape)
        noisy = np.clip(np.rint(clean + noise), 0, 255).astype(np.uint8)
        with mock.patch.object(cv, 'resize', side_effect=AssertionError):
            out = ffdnet.ffdnet_rgb(noisy, .50)
        # Full-frame, 3-channel PSNR. This is a synthetic sanity check.
        self.assertGreater(cv.PSNR(clean, out), cv.PSNR(clean, noisy) + 3.0)

    def test_tile_seams_both_axes(self):
        rgb = self.clean[125:282, 162:343].copy()
        reference = ffdnet._process(rgb, 16.5, 512)
        tiled = ffdnet._process(rgb, 16.5, 64)
        self.assertLessEqual(cv.norm(reference, tiled, cv.NORM_INF), 1)
        self.assertLess(np.abs(reference.astype(np.float32) - tiled).mean(), 0.001)

    def test_bad_model_rejected_before_opencv(self):
        with (mock.patch.object(Path, 'read_bytes', return_value=b'wrong file'),
              mock.patch.object(cv.dnn, 'readNetFromONNX', side_effect=AssertionError),
              self.assertRaisesRegex(RuntimeError, 'SHA-256')):
            ffdnet._load_net()

    def test_unshuffle_shuffle_is_identity(self):
        class PassThrough:
            def setInput(self, packed):
                self.packed = packed

            def forward(self):
                return self.packed[:, :12]

        sample = self.clean[20:53, 33:66]
        out = ffdnet._tile_rgb(PassThrough(), sample, 15.)
        np.testing.assert_array_equal(out, sample)


if __name__ == '__main__':
    unittest.main()

