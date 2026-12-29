"""Run: python -m unittest discover -s tests -p test_evaluate_v4.py"""
import json
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts.evaluate_v4 import ROOT, PROFILE_NAMES, degrade_phone, evaluate, fixtures, summarize


class EvaluateV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = fixtures(ROOT / "examples" / "nasa-astronaut.png")
        cls.portrait = cls.samples[0][1]

    def test_source_roi_and_chart_on_native_grid(self):
        def forbidden(*args, **kwargs):
            self.fail("Images must not be resized")

        with patch.object(cv, "resize", forbidden):
            self.assertEqual([name for name, _ in self.samples], ["portrait", "detail", "chart"])
            self.assertEqual([img.shape for _, img in self.samples],
                             [(144, 144, 3), (176, 176, 3), (160, 192, 3)])
            data = evaluate(self.samples, ["identity"], .55, lambda rgb, *_: rgb)
            self.assertEqual(len(data), 33)  # three fixtures, five × two noisy profiles + clean
            for case in data:
                self.assertEqual(case["items"][1]["delta_ssim"], 0)
            json.dumps(data, allow_nan=False)

    def test_reproducible_degradation_but_seed_variation(self):
        for kind in PROFILE_NAMES:
            with self.subTest(profile=kind):
                dirty, params = degrade_phone(self.portrait, kind, 91)
                repeat, _ = degrade_phone(self.portrait, kind, 91)
                other, _ = degrade_phone(self.portrait, kind, 307)
                np.testing.assert_array_equal(dirty, repeat)
                self.assertEqual(dirty.shape, self.portrait.shape)
                self.assertEqual(dirty.dtype, np.uint8)
                self.assertFalse(np.shares_memory(dirty, self.portrait))
                self.assertEqual(set(params), {"blur", "motion", "angle"})
                if kind == "clean":
                    np.testing.assert_array_equal(dirty, self.portrait)
                else:
                    self.assertFalse(np.array_equal(dirty, other))

    def test_known_and_wrong_kernel_priors_are_distinct(self):
        truth, matched = degrade_phone(self.portrait, "shake_known", 32)
        mismatch, wrong = degrade_phone(self.portrait, "severe_mismatch", 32)
        self.assertEqual((matched["motion"], matched["angle"]), (8, 23))
        self.assertEqual((wrong["motion"], wrong["angle"]), (8, 0))
        self.assertFalse(np.array_equal(truth, mismatch))

    def test_baseline_summary_flags_and_isolated_mutations(self):
        prior = degrade_phone(self.portrait, "phone_mild", 91)[0]
        def run(img, method, strength, params):
            np.testing.assert_array_equal(img, prior)
            self.assertEqual(strength, .55)
            self.assertNotIn("contaminated", params)
            params["contaminated"] = 1
            if method == "regression":
                img[:] = 0
            return img

        data = evaluate([("portrait", self.portrait)], ["regression", "identity"], .55,
                        run, seeds=(91,), kinds=("phone_mild",))
        bad, identity = summarize(data)
        self.assertEqual(bad["psnr_below_input"], 1)
        self.assertEqual(bad["ssim_below_input"], 1)
        self.assertLess(bad["median_delta_psnr"], -0.1)
        self.assertGreater(bad["median_delta_edge_mae"], 0)
        self.assertEqual(identity["psnr_below_input"], 0)
        self.assertEqual(identity["median_delta_ssim"], 0)

    def test_clean_input_infinite_psnr(self):
        data = evaluate(self.samples[:1], ["identity"], .55, lambda rgb, *_: rgb,
                        kinds=("clean",))
        base, row = data[0]["items"]
        self.assertTrue(base["psnr_infinite"])
        self.assertIsNone(row["delta_psnr"])
        self.assertFalse(row["psnr_below_input"])
        json.dumps(data, allow_nan=False)

    def test_chroma_drift_is_detected_with_exact_luma(self):
        ref = np.full((23, 29, 3), 128, np.uint8)
        tint = (ref.astype(int) + [15, -9, 7]).astype(np.uint8)
        row = evaluate([("flat", ref)], ["tint"], 1, lambda *_: tint,
                       kinds=("clean",))[0]["items"][1]
        self.assertTrue(row["psnr_infinite"])
        self.assertEqual(row["ssim"], 1)
        self.assertGreater(row["delta_chroma_error"], 9)

    def test_detail_is_not_an_identity_on_a_native_portrait(self):
        from srlab.image.native_detail import detail_rgb

        detail = detail_rgb(self.portrait, .55)
        self.assertEqual(detail.shape, self.portrait.shape)
        self.assertFalse(np.array_equal(detail, self.portrait))
        np.testing.assert_array_equal(detail_rgb(self.portrait, 0), self.portrait)

    def test_geometry_change_or_wrong_type_fails(self):
        for wrong in [self.portrait[:-1], self.portrait.astype(float), self.portrait[..., 0]]:
            with self.assertRaises(ValueError):
                evaluate(self.samples[:1], ["bad"], .55, lambda *_: wrong, kinds=("clean",))


if __name__ == "__main__":
    unittest.main()

