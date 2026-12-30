"""Tests that only 1x learned restoration uses 16-bit GPU inference."""
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from srlab.core import engine, runtime
from srlab.image import ffdnet, jpeg_ai, learned, superres
from srlab.image.area import blend_area

ROOT = Path(__file__).resolve().parents[1]


def record_networks(*modules, force_fast=None):
    """Replace Network in each module with a recording wrapper calling the real Network."""
    calls = []
    real = engine.Network

    def make_wrapper(mod_name):
        def wrapped(model, gpu=True, fast=False, other=None, share=1.):
            actual_fast = fast if force_fast is None else force_fast
            net = real(model, gpu=gpu, fast=actual_fast, other=other, share=share)
            calls.append((mod_name, bool(fast), net))
            return net
        return wrapped

    stack = ExitStack()
    for mod in modules:
        stack.enter_context(patch.object(mod, 'Network', make_wrapper(mod.__name__)))
    return stack, calls


def synthetic_scene(h: int, w: int) -> np.ndarray:
    """Build a textured RGB test photo in code without external image files."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = 120 + 45 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 25 * np.sin((xx + yy) / 7.0)
    g = 115 + 40 * np.cos(xx / 19.0 + yy / 31.0) + 20 * np.sin(xx / 5.0)
    b = 125 + 50 * np.sin(yy / 13.0) * np.cos((xx - yy) / 29.0)
    noise = np.random.default_rng(11).normal(0, 8, (h, w, 3))
    return np.clip(np.rint(np.stack([r, g, b], axis=2) + noise), 0, 255).astype(np.uint8)


def soft_disc(h: int, w: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return np.clip(255 * (1.3 - np.hypot(yy - cy, xx - cx) / r), 0, 255).astype(np.uint8)


class FastPhotoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT / 'examples' / 'nasa-astronaut.png') as im:
            cls.src = np.array(im.convert('RGB'))

    def test_repair_asks_for_16_bits(self):
        crop = self.src[:48, :48]
        for denoise in (1.0, 0.5, 0.0):
            with self.subTest(denoise=denoise):
                stack, calls = record_networks(learned, superres)
                with stack:
                    learned.learned_rgb(crop, 0.55, denoise)
                self.assertTrue(calls)
                self.assertTrue(all(fast for _, fast, _ in calls), calls)

    def test_the_other_networks_stay_at_32_bits(self):
        crop = self.src[:48, :48]
        cases = (
            ('sr_ai_100', lambda: superres.upscale_rgb(crop, 2, 'sr_ai', 0.55, 1.0)),
            ('sr_ai_025', lambda: superres.upscale_rgb(crop, 2, 'sr_ai', 0.55, 0.25)),
            ('sr_text', lambda: superres.upscale_rgb(crop, 2, 'sr_text', 0.55)),
            ('ffdnet', lambda: ffdnet.ffdnet_rgb(crop, 0.55)),
            ('jpeg_ai', lambda: jpeg_ai.deblock_ai_rgb(crop, 0.55)),
        )
        for name, fn in cases:
            with self.subTest(name):
                stack, calls = record_networks(superres, ffdnet, jpeg_ai)
                with stack:
                    fn()
                self.assertTrue(calls)
                self.assertTrue(all(not fast for _, fast, _ in calls), calls)

    def test_loaders_stay_at_32_bits_by_default(self):
        loaders = (
            ('superres_100', lambda: superres.load_network()),
            ('superres_050', lambda: superres.load_network(0.5)),
            ('superres_000', lambda: superres.load_network(0.0)),
            ('learned_100', lambda: learned._load()),
            ('learned_050', lambda: learned._load(0.5)),
            ('learned_000', lambda: learned._load(0.0)),
        )
        for name, fn in loaders:
            with self.subTest(name):
                stack, calls = record_networks(learned, superres)
                with stack:
                    fn()
                self.assertTrue(calls)
                self.assertTrue(all(not fast for _, fast, _ in calls), calls)

    @unittest.skipUnless(engine.gpu_name(), 'no Intel GPU')
    def test_16_bits_change_little(self):
        for denoise in (1.0, 0.25):
            with self.subTest(denoise=denoise):
                stack16, calls16 = record_networks(learned, superres)
                with stack16:
                    got = learned.learned_rgb(self.src, 0.55, denoise)
                self.assertTrue(calls16)
                self.assertTrue(all(net.device for _, _, net in calls16))
                stack32, _ = record_networks(learned, superres, force_fast=False)
                with stack32:
                    ref = learned.learned_rgb(self.src, 0.55, denoise)
                diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
                self.assertLessEqual(int(diff.max()), 4)
                self.assertLessEqual(float(np.percentile(diff, 99.9)), 1.0)

    def test_without_a_gpu_nothing_changes(self):
        crop = self.src[:160, :160]
        with patch.object(engine, 'gpu_name', return_value=''):
            for denoise in (1.0, 0.25):
                with self.subTest(denoise=denoise):
                    got = learned.learned_rgb(crop, 0.55, denoise)
                    stack, _ = record_networks(learned, superres, force_fast=False)
                    with stack:
                        ref = learned.learned_rgb(crop, 0.55, denoise)
                    np.testing.assert_array_equal(got, ref)

    @unittest.skipUnless(engine.gpu_name(), 'no Intel GPU')
    def test_a_marked_area_equals_the_whole_photo(self):
        photo = synthetic_scene(900, 1300)
        # Crosses both y=320 and x=640 tile borders while skipping distant tiles.
        mask = soft_disc(900, 1300, 320, 640, 90)
        whole = learned.learned_rgb(photo, 0.55, 0.25)
        with runtime.only(mask):
            part = learned.learned_rgb(photo, 0.55, 0.25)
        got = blend_area(photo, part, mask)
        np.testing.assert_array_equal(got, blend_area(photo, whole, mask))
        np.testing.assert_array_equal(got[mask == 0], photo[mask == 0])
        np.testing.assert_array_equal(got[mask == 255], whole[mask == 255])


if __name__ == '__main__':
    unittest.main()
