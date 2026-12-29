"""Run: python -m unittest discover -s tests -p test_restore_bench.py"""
import json
import math
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from srlab.bench.restore_bench import DEGRADATIONS, benchmark_restore, degrade
from srlab.image.deblur import make_psf


class RestoreBenchTests(unittest.TestCase):
    def setUp(self):
        # Odd dimensions: neither a multiple of a JPEG block nor an even size.
        self.ref = np.random.default_rng(206).integers(0, 256, (41, 57, 3), np.uint8)

    def test_all_degradations_same_size_and_same_data_per_method(self):
        ref = self.ref.copy()
        for kind in DEGRADATIONS:
            with self.subTest(kind=kind):
                target = degrade(ref, kind)
                self.assertEqual(target.shape, self.ref.shape)
                self.assertEqual(target.dtype, np.uint8)
                self.assertFalse(np.array_equal(target, ref))
                self.assertFalse(np.shares_memory(target, ref))

                def run(img, name, strength, settings):
                    np.testing.assert_array_equal(img, target)
                    self.assertEqual(strength, .65)
                    self.assertNotIn("contaminated", settings)
                    settings["contaminated"] = True
                    if name == "in_place":
                        img[:] = 0
                    return img

                info = benchmark_restore(ref, ["in_place", "identity"], .65, kind, {}, run)
                self.assertEqual(info["reference"], {"height": 41, "width": 57})
                self.assertEqual(info["degraded"], info["reference"])
                self.assertEqual(info["protocol"]["border_px"], 8)
                self.assertEqual(info["protocol"]["known_kernel"], kind in ("blur", "mixed", "motion"))
                self.assertEqual([r["method"] for r in info["items"]], ["input", "in_place", "identity"])
                baseline, _, identity = info["items"]
                self.assertEqual(baseline["ms"], 0)
                self.assertGreaterEqual(identity["ms"], 0)
                self.assertEqual(baseline["psnr"], identity["psnr"])
                self.assertEqual(baseline["ssim"], identity["ssim"])
                self.assertTrue(-1 <= baseline["ssim"] <= 1)
                self.assertTrue(math.isfinite(baseline["psnr"]))
                json.dumps(info, allow_nan=False)
                np.testing.assert_array_equal(ref, self.ref)

    def test_noise_is_reproducible_unbiased_and_independent_per_channel(self):
        blank = np.full((257, 73, 3), 128, np.uint8)
        x = degrade(blank, "noise")
        np.testing.assert_array_equal(x, degrade(blank, "noise"))
        self.assertAlmostEqual(float(x.mean()), 128, delta=.35)
        self.assertAlmostEqual(float(x.std()), 15, delta=.35)
        self.assertLess(abs(np.corrcoef(x[..., 0].ravel(), x[..., 2].ravel())[0, 1]), .05)

    def test_jpeg_rgb_order_and_setting(self):
        original = np.full_like(self.ref, [244, 96, 8])
        decoded = degrade(original, "jpeg")
        self.assertLessEqual(np.max(np.abs(original.astype(int) - decoded)), 4)
        flags = [cv.IMWRITE_JPEG_QUALITY, 35,
                 cv.IMWRITE_JPEG_SAMPLING_FACTOR, cv.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        ok, data = cv.imencode(".jpg", self.ref[:, :, ::-1], flags)
        self.assertTrue(ok)
        expected = cv.imdecode(data, cv.IMREAD_COLOR)[:, :, ::-1]
        np.testing.assert_array_equal(degrade(self.ref, "jpeg"), expected)

    def test_simulation_matches_effective_kernel_without_mutating_params(self):
        for kind, incoming, expected_motion in [
            ("blur", {"blur": 1.7, "motion": 15}, 0),
            ("motion", {"motion": 0, "angle": 41}, 9),
            ("motion", {"motion": 6.5, "angle": -20}, 6.5),
            ("mixed", {"motion": 9}, 0),
        ]:
            with self.subTest(kind=kind, incoming=incoming):
                before = incoming.copy()
                def check(img, method, strength, settings):
                    self.assertEqual(settings["motion"], expected_motion)
                    self.assertEqual(settings["angle"], before.get("angle", 0))
                    self.assertEqual(settings["blur"], before.get("blur", 1.2))
                    if kind != "mixed":
                        psf = make_psf(**settings)
                        expected = cv.filter2D(self.ref, -1, psf, borderType=cv.BORDER_REFLECT_101)
                        np.testing.assert_array_equal(img, expected)
                    return img

                info = benchmark_restore(self.ref, ["mock"], 1, kind, incoming, check)
                self.assertEqual(before, incoming)
                if kind == "mixed":
                    self.assertEqual(info["protocol"]["steps"], [
                        {"type": "gaussian_blur", "sigma_px": 1.2},
                        {"type": "rgb_noise", "sigma": 8, "seed": 42},
                        {"type": "jpeg", "quality": 60, "sampling": "4:4:4"},
                    ])

    def test_exact_match_and_scoring_border(self):
        def run(img, method, strength, params):
            pred = np.zeros_like(self.ref)
            pred[8:-8, 8:-8] = self.ref[8:-8, 8:-8]
            return pred

        report = benchmark_restore(self.ref, ["oracle"], 1, "noise", None, run)
        row = report["items"][1]
        self.assertTrue(row["psnr_infinite"])
        self.assertIsNone(row["psnr"])
        self.assertEqual(row["ssim"], 1)
        json.dumps(report, allow_nan=False)

    def test_small_images_null_ssim_and_one_valid_window(self):
        for short_side, ssim in [(3, None), (12, None), (13, 1)]:
            img = self.ref[:short_side, :short_side]
            result = benchmark_restore(img, ["oracle"], .5, "noise", {}, lambda *_: img)
            self.assertEqual(result["items"][1]["ssim"], ssim)
            json.dumps(result, allow_nan=False)

    def test_luma_psnr_and_striped_ssim(self):
        ref = np.zeros_like(self.ref)
        red = ref.copy()
        red[..., 0] = 100
        with patch("srlab.bench.benchmark._STRIPE_PIXELS", 86):  # windows span multiple stripes
            row = benchmark_restore(ref, ["red"], 1, "noise", {}, lambda *_: red)["items"][1]
        self.assertAlmostEqual(row["psnr"], 20 * math.log10(255 / 29.9), places=10)
        c1 = (0.01 * 255) ** 2
        self.assertAlmostEqual(row["ssim"], c1 / (29.9 ** 2 + c1), places=10)

    def test_invalid_settings_and_results(self):
        for img, methods, kind in [(self.ref[:2], ["a"], "noise"),
                                   (self.ref[..., 0], ["a"], "noise"),
                                   (self.ref, [], "blur"),
                                   (self.ref, ["input"], "noise"),
                                   (self.ref, ["a"], "unknown")]:
            with self.assertRaises(ValueError):
                benchmark_restore(img, methods, 1, kind, {}, lambda *_: self.fail())
        for wrong in [None, self.ref[1:], self.ref[..., 0], self.ref.astype(float)]:
            with self.assertRaises(ValueError):
                benchmark_restore(self.ref, ["bad"], .5, "noise", {}, lambda *_: wrong)


if __name__ == "__main__":
    unittest.main()
