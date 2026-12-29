"""Native-grid deconvolution tests. No external data or network needed."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from srlab.image import deblur
from srlab.image.deblur import deblur_rgb, make_psf


def scene():
    """Synthetic chart with ramps, repeated thin strokes and sharp boundaries."""
    y, x = np.mgrid[:257, :313]
    g = (92 + 30 * np.sin(x / 4) + 18 * np.cos(y / 6)).astype(np.uint8)
    cv.rectangle(g, (23, 67), (90, 135), 220, -1)
    cv.circle(g, (223, 160), 43, 20, -1)
    cv.putText(g, 'TEST', (24, 215), cv.FONT_HERSHEY_DUPLEX, 1.55, 240, 2, cv.LINE_AA)
    for i in range(12):
        cv.line(g, (100 + 13 * i, 20), (101 + 13 * i, 100), 220, 1)
    return np.repeat(g[:, :, None], 3, axis=2)


def motion_exposure(img, angle):
    """Forward model independent of the tested kernel: average 9 camera poses."""
    h, w = img.shape[:2]
    a = np.deg2rad(angle)
    accum = np.zeros_like(img, dtype=np.float32)
    source = img.astype(np.float32)
    for t in range(-4, 5):
        transform = np.float32([[1, 0, t * np.cos(a)], [0, 1, t * np.sin(a)]])
        accum += cv.warpAffine(source, transform, (w, h), borderMode=cv.BORDER_REFLECT_101)
    return np.rint(accum / 9).astype(np.uint8)


class DeblurTests(unittest.TestCase):
    def test_psf(self):
        for params in [(1.2, 0, 0), (1, 2.5, 32), (1, 20, -44), (1, 9, 0)]:
            psf = make_psf(*params)
            self.assertAlmostEqual(float(psf.sum()), 1, places=6)
            self.assertTrue(np.all(psf >= 0))
            np.testing.assert_allclose(psf, psf[::-1, ::-1], atol=1e-7)
        horizontal = make_psf(motion=9)
        np.testing.assert_allclose(horizontal[4], np.full(9, 1 / 9))
        np.testing.assert_allclose(horizontal.T, make_psf(motion=9, angle=90), atol=1e-7)
        np.testing.assert_allclose(make_psf(motion=7, angle=-31),
                                   make_psf(motion=7, angle=149), atol=1e-7)

    def test_native_grid_identity_and_input_preservation(self):
        rgb = scene()[:, ::-1]  # non-contiguous, odd-sized input
        before = rgb.copy()
        for kwargs in [dict(strength=0), dict(strength=1, motion=1), dict(strength=1, blur=0)]:
            result = deblur_rgb(rgb, **kwargs)
            self.assertFalse(np.shares_memory(rgb, result))
            np.testing.assert_array_equal(result, before)
        result = deblur_rgb(rgb, 1, motion=9)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, rgb.shape)
        np.testing.assert_array_equal(rgb, before)
        self.assertFalse(np.array_equal(rgb, result))

    def test_preserve_uniform_rgb_and_degenerate_axes(self):
        for shape in [(1, 1, 3), (1, 33, 3), (61, 1, 3), (137, 201, 3)]:
            rgb = np.full(shape, (30, 246, 171), dtype=np.uint8)
            for motion in [0, 9]:
                np.testing.assert_array_equal(deblur_rgb(rgb, .8, motion=motion), rgb)

    def test_matched_physical_blur_improves_psnr(self):
        ref = scene()
        for motion, angle, minimum_gain in [(0, 0, .35), (9, 0, 1.5), (9, 27, 1.5)]:
            with self.subTest(motion=motion, angle=angle):
                lr = (motion_exposure(ref, angle) if motion
                      else cv.GaussianBlur(ref, (0, 0), 1.2))
                out = deblur_rgb(lr, .8, blur=1.2, motion=motion, angle=angle)
                self.assertGreater(cv.PSNR(ref, out) - cv.PSNR(ref, lr), minimum_gain)

    def test_mismatched_axis_can_worsen_results(self):
        # A negative control: no unconditional quality claim on unknown photos.
        ref = scene()
        img = motion_exposure(ref, 0)
        wrong = deblur_rgb(img, .8, motion=9, angle=90)
        self.assertLess(cv.PSNR(ref, wrong), cv.PSNR(ref, img))

    def test_halo_tiles_match_single_tile(self):
        img = motion_exposure(scene(), 27)
        for motion in (0, 9):
            with patch.object(deblur, '_TILE', 512):
                whole = deblur_rgb(img, .85, motion=motion, angle=27)
            with patch.object(deblur, '_TILE', 79):
                tiled = deblur_rgb(img, .85, motion=motion, angle=27)
            np.testing.assert_allclose(tiled, whole, rtol=0, atol=1)

    def test_noise_and_ringing_bounds(self):
        y = np.random.default_rng(7).normal(127, 9, (223, 213)).astype(np.uint8)
        noisy = np.repeat(y[..., None], 3, axis=2)
        step = np.full_like(noisy, 50)
        step[:, 100:] = 200
        for motion in (0, 9):
            out = deblur_rgb(noisy, .8, motion=motion)
            self.assertLess(out.std(), 1.05 * noisy.std())
            blurred = cv.filter2D(step, -1, make_psf(motion=motion))
            out = deblur_rgb(blurred, .8, motion=motion)
            self.assertGreaterEqual(out.min(), 40)
            self.assertLessEqual(out.max(), 210)
            np.testing.assert_array_equal(out[:, [0, -1]], step[:, [0, -1]])

    def test_reject_invalid_data(self):
        img = scene()
        for bad in [img[:0], img[:, :, 0], img.astype(np.float32), img[:, :, :2]]:
            with self.assertRaises(ValueError):
                deblur_rgb(bad, .8)
        for strength in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                deblur_rgb(img, strength)
        for kwargs in [dict(motion=.2), dict(motion=32), dict(motion=np.inf),
                       dict(blur=-1), dict(blur=np.nan), dict(angle=np.nan)]:
            with self.assertRaises(ValueError):
                deblur_rgb(img, .8, **kwargs)


if __name__ == '__main__':
    unittest.main()
