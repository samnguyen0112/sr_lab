"""Controlled, reproducible v4 tests; no quality claim on all photographs."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from srlab.image import profiles
from srlab.image.profiles import MODES, profile_rgb


def rgb(y):
    return np.repeat(y[..., None], 3, axis=-1)


def texture():
    y, x = np.mgrid[:197, :241]
    mode = 125 + 13*np.sin(x/2.6) + 5*np.sin(y/3.9)
    return rgb(np.rint(mode).astype(np.uint8))


def gray(image):
    return cv.cvtColor(image, cv.COLOR_RGB2GRAY)


class ProfilesTest(unittest.TestCase):
    def test_native_size_zero_is_exact_and_source_unchanged(self):
        inp = texture()[:, ::-1]
        backup = inp.copy()
        for mode in MODES:
            with self.subTest(mode=mode):
                out = profile_rgb(inp, mode, 0)
                self.assertFalse(np.shares_memory(inp, out))
                np.testing.assert_array_equal(out, inp)
                out = profile_rgb(inp, mode, .8)
                self.assertEqual(out.shape, inp.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertFalse(np.shares_memory(inp, out))
                np.testing.assert_array_equal(inp, backup)

    def test_portrait_preserves_skinlike_texture_and_channel_differences(self):
        neutral = texture()
        skin = (neutral.astype(np.int16) + [26, -6, -33]).astype(np.uint8)
        b = profile_rgb(skin, "portrait", 1)
        change = b.astype(np.int16) - skin
        np.testing.assert_array_equal(change, np.broadcast_to(change[..., :1], change.shape))
        self.assertGreater(gray(b).mean() - gray(skin).mean(), 1)
        self.assertAlmostEqual(gray(skin).std(), gray(b).std(), delta=.28)
        n = profile_rgb(neutral, "portrait", 1)
        self.assertGreater(gray(n).std()-gray(neutral).std(), .33)

    def test_landscape_enhances_medium_scale_texture(self):
        a = texture()
        b = profile_rgb(a, "landscape", 1)
        c = profile_rgb(a, "portrait", 1)
        self.assertGreater(gray(b).std(), 1.1*gray(a).std())
        self.assertGreater(gray(b).std(), 1.05*gray(c).std())
        self.assertLess(np.abs(b.astype(np.int16)-a).max(), 15)

    def test_phone_reduces_shadow_noise_more_than_other_styles(self):
        rng = np.random.default_rng(7)
        y = np.clip(np.rint(rng.normal(64, 8, (175, 185))), 0, 255).astype(np.uint8)
        a = rgb(y)
        b = gray(profile_rgb(a, "phone", 1))
        c = gray(profile_rgb(a, "landscape", 1))
        self.assertLess(b.std(), .72*y.std())
        self.assertLess(b.std(), .80*c.std())
        self.assertGreater(b.mean()-y.mean(), 4)
        self.assertLess(b.mean()-y.mean(), 8)

    def test_chroma_noise_in_flat_area_without_luma_noise(self):
        rng = np.random.default_rng(5)
        a = np.full((151, 199, 3), [144, 127, 104], np.float32)
        v = rng.normal(0, 7, a.shape[:2])
        a = np.clip(np.rint(a+v[..., None]*[1, -.5, 0]), 0, 255).astype(np.uint8)

        def rg_stdev(img):
            return (img[..., 0].astype(np.float32)-img[..., 1]).std()
        self.assertLess(gray(a).std(), .6)
        self.assertLess(rg_stdev(profile_rgb(a, "phone", 1)), .8*rg_stdev(a))
        self.assertLessEqual(rg_stdev(profile_rgb(a, "landscape", 1)), 1.02*rg_stdev(a))

    def test_highlights_and_clipped_endpoints_are_unchanged(self):
        swatches = [[0, 0, 0], [255, 255, 255], [253, 253, 253]]
        a = np.tile(np.asarray(swatches, dtype=np.uint8)[None, :, :], (131, 51, 1))
        for mode in MODES:
            np.testing.assert_array_equal(profile_rgb(a, mode, 1), a)

    def test_tiled_canvas_matches_full_canvas(self):
        a = texture()
        a[:, 162:, :] = (120, 85, 61)
        for mode in MODES:
            with patch.object(profiles, "_TILE", 67):
                tiled = profile_rgb(a, mode, .9)
            with patch.object(profiles, "_TILE", 500):
                whole = profile_rgb(a, mode, .9)
            np.testing.assert_allclose(tiled, whole, atol=1, rtol=0)

    def test_very_narrow_and_arbitrary_saturated_input(self):
        for shape in [(1, 23, 3), (47, 1, 3), (1, 1, 3), (2, 3, 3)]:
            a = np.random.default_rng(4).integers(0, 256, size=shape, dtype=np.uint8)
            a[..., 0] = 255
            a[..., 2] = 0
            for mode in MODES:
                out = profile_rgb(a, mode, 1)
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, np.uint8)

    def test_invalid_settings(self):
        a = texture()
        for mode, level in (("other", 0), ("phone", -.05), ("portrait", np.nan),
                            ("landscape", 1.1), ("phone", np.inf)):
            with self.assertRaises(ValueError):
                profile_rgb(a, mode, level)
        for b in [a[:, :, 0], a[:, :, :2], a[:0], a.astype(np.int16)]:
            with self.assertRaises(ValueError):
                profile_rgb(b, "portrait", 1)


if __name__ == "__main__":
    unittest.main()
