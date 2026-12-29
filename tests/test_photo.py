"""Direct tests for finish_photo(): moderate saturation boost and neutral grayscale invariance."""
import unittest

import cv2 as cv
import numpy as np

from srlab.image.photo import finish_photo


class FinishPhotoTests(unittest.TestCase):
    def test_moderate_colors_become_more_saturated_while_gray_stays_gray(self):
        # Moderate midtone colors with max(|Cr-128|, |Cb-128|) in [20, 35], where saturation gain is active.
        swatches = (
            ('warm', (128, 156, 110)),
            ('teal', (128, 102, 146)),
            ('green', (128, 102, 106)),
            ('blue', (128, 110, 158)),
        )
        for name, (y, cr, cb) in swatches:
            ycc = np.empty((32, 32, 3), dtype=np.uint8)
            ycc[..., 0], ycc[..., 1], ycc[..., 2] = y, cr, cb
            rgb = cv.cvtColor(ycc, cv.COLOR_YCrCb2RGB)
            before = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb).astype(np.float32)
            chroma_before = float(np.hypot(before[..., 1] - 128.0, before[..., 2] - 128.0).mean())
            self.assertTrue(20.0 <= float(np.maximum(np.abs(before[..., 1] - 128.0), np.abs(before[..., 2] - 128.0)).mean()) <= 35.0)

            with self.subTest(name=name, strength=0.55):
                out = finish_photo(rgb, 0.55)
                after = cv.cvtColor(out, cv.COLOR_RGB2YCrCb).astype(np.float32)
                chroma_after = float(np.hypot(after[..., 1] - 128.0, after[..., 2] - 128.0).mean())
                self.assertGreater(chroma_after, chroma_before + 1.2)

            with self.subTest(name=name, strength=1.0):
                out = finish_photo(rgb, 1.0)
                after = cv.cvtColor(out, cv.COLOR_RGB2YCrCb).astype(np.float32)
                chroma_after = float(np.hypot(after[..., 1] - 128.0, after[..., 2] - 128.0).mean())
                self.assertGreater(chroma_after, chroma_before + 2.5)

        # Pure grayscale ramp must stay strictly neutral (R == G == B, Cr == Cb == 128).
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :], (32, 1))
        gray_rgb = np.stack([ramp, ramp, ramp], axis=-1)
        out_gray = finish_photo(gray_rgb, 1.0)
        np.testing.assert_array_equal(out_gray[..., 0], out_gray[..., 1])
        np.testing.assert_array_equal(out_gray[..., 1], out_gray[..., 2])
        ycc_gray = cv.cvtColor(out_gray, cv.COLOR_RGB2YCrCb)
        np.testing.assert_array_equal(ycc_gray[..., 1], 128)
        np.testing.assert_array_equal(ycc_gray[..., 2], 128)


if __name__ == '__main__':
    unittest.main()
