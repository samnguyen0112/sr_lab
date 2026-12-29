"""What Auto takes for phone grain and for visible JPEG blocks."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.image.deblur import make_psf
from srlab.image.recommendations import BLOCKS_SEEN, BLOCKS_STRENGTH, LABELS, _grain_level, analyze
from srlab.image.restore import METHODS, deblock_rgb, restore_image
from srlab.server.app import app


def scene():
    """Clean photo stand-in: tones from dark to bright, with edges and flat places."""
    y, x = np.mgrid[:640, :900].astype(np.float32)
    rgb = np.dstack([30+x/5, 35+x/6+y/30, 45+x/6])
    for i, tone in enumerate(((60, 45, 40), (190, 160, 130), (90, 120, 70), (40, 60, 110), (215, 205, 190))):
        cv.rectangle(rgb, (40+170*i, 120), (150+170*i, 330), tone, -1, cv.LINE_AA)
        cv.circle(rgb, (95+170*i, 470), 50, tone[::-1], -1, cv.LINE_AA)
    return np.uint8(np.clip(cv.GaussianBlur(rgb, (0, 0), .6), 0, 255))


def phone_grain(rgb, sigma, size=1.):
    """Grain after a phone's smoothing: neighbouring pixels vary together."""
    z = cv.GaussianBlur(np.random.default_rng(5).normal(0, 1, rgb.shape[:2]).astype(np.float32), (0, 0), size)
    return np.uint8(np.clip(np.rint(rgb+(z*sigma/z.std())[..., None]), 0, 255))


def jpeg(rgb, quality):
    f = BytesIO()
    Image.fromarray(rgb).save(f, 'JPEG', quality=quality)
    f.seek(0)
    with Image.open(f) as im:
        return np.array(im)


class AutoCueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = scene()

    def test_strength_follows_the_size_and_level_of_clear_grain(self):
        self.assertNotIn(analyze(self.clean)['method'], ('denoise', 'ml_denoise'))
        for quality in (None, 90):
            with self.subTest(quality):
                got = [phone_grain(self.clean, sigma, size) for sigma, size in ((5, .7), (8, .7), (8, 1.))]
                got = [analyze(rgb if quality is None else jpeg(rgb, quality)) for rgb in got]
                self.assertEqual([g['method'] for g in got], ['ml_denoise']*3)
                small, strong, clumped = (g['strength'] for g in got)
                self.assertGreaterEqual(small, .25)
                self.assertGreater(strong, small+.1)
                self.assertGreaterEqual(clumped, strong)
                self.assertLessEqual(clumped, .8)

    def test_chosen_strength_brings_the_photo_closer_to_the_clean_one(self):
        for sigma, size in ((5, .7), (8, .7), (8, 1.)):
            with self.subTest(sigma=sigma, size=size):
                rgb = phone_grain(self.clean, sigma, size)
                got = analyze(rgb)
                out = restore_image(rgb, got['method'], got['strength'], {})
                self.assertGreater(_scores(self.clean, out, 8)['psnr'], _scores(self.clean, rgb, 8)['psnr']+1)

    def test_level_grows_with_grain_and_allows_one_smoothed_tone(self):
        levels = [_grain_level(cv.cvtColor(phone_grain(self.clean, s), cv.COLOR_RGB2GRAY)) for s in (0, 3, 6, 9)]
        self.assertEqual(levels, sorted(levels))
        self.assertLess(levels[0], .5)
        sky = phone_grain(self.clean, 6, .7)
        sky[:120] = 215  # phones often smooth the sky fully
        self.assertEqual(analyze(sky)['method'], 'ml_denoise')

    def test_texture_and_city_lights_are_not_grain(self):
        rng = np.random.default_rng(2)
        leaves = self.clean.copy()
        spots = cv.GaussianBlur(rng.normal(0, 1, (640, 450)).astype(np.float32), (0, 0), 1.)
        leaves[:, :450] = np.uint8(np.clip(leaves[:, :450]+(25*spots/spots.std())[..., None], 0, 255))
        night = np.full((640, 900, 3), 6, np.uint8)
        for y, x in zip(rng.integers(330, 600, 1500), rng.integers(20, 880, 1500)):
            cv.circle(night, (int(x), int(y)), 2, tuple(int(v) for v in rng.integers(60, 255, 3)), -1, cv.LINE_AA)
        for name, rgb in (('leaves', leaves), ('night', night)):
            with self.subTest(name):
                self.assertNotIn(analyze(rgb)['method'], ('denoise', 'ml_denoise'))

    def test_only_visible_jpeg_blocks_count(self):
        with Image.open(Path(__file__).resolve().parents[1]/'examples/nasa-astronaut.png') as im:
            photo = np.array(im.convert('RGB'))
        for quality, seen in ((95, False), (75, False), (50, False), (12, True)):
            with self.subTest(quality):
                got = analyze(jpeg(photo, quality))
                self.assertEqual(got['signals']['blockiness'] >= BLOCKS_SEEN, seen)
                self.assertEqual(got['method'] == 'jpeg_ai', seen)

    def test_visible_blocks_get_the_repair_that_scores_best(self):
        with Image.open(Path(__file__).resolve().parents[1]/'examples/nasa-astronaut.png') as im:
            photo = np.array(im.convert('RGB'))
        for quality in (10, 15):
            blocky, f = jpeg(photo, quality), BytesIO()
            got = analyze(blocky)
            self.assertEqual((got['method'], got['label'], got['strength']), ('jpeg_ai', 'Giảm nén AI', BLOCKS_STRENGTH))
            Image.fromarray(blocky).save(f, 'PNG')
            sent = app.test_client().post('/api/restore', data={'image': (BytesIO(f.getvalue()), 'a.png'), 'method': 'auto', 'strength': '.55'})
            self.assertEqual(sent.headers['X-Applied-Method'], 'jpeg_ai')
            with Image.open(BytesIO(sent.data)) as im:
                auto = _scores(photo, np.array(im), 8)
            classic = _scores(photo, deblock_rgb(blocky, .5), 8)
            with self.subTest(quality=quality):
                self.assertGreater(auto['psnr'], classic['psnr']+.7)
                self.assertGreater(auto['ssim'], classic['ssim']+.005)

    def test_every_choice_has_a_name(self):
        self.assertLessEqual(set(LABELS), set(METHODS))
        self.assertLessEqual(set(METHODS)-{'auto', 'restore', 'photo'}, set(LABELS))

    def test_the_slow_grain_trial_runs_once_and_only_when_it_decides(self):
        with Image.open(Path(__file__).resolve().parents[1]/'examples/nasa-astronaut.png') as im:
            photo = np.array(im.convert('RGB'))
        small = cv.resize(photo, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        shaken = cv.filter2D(small, -1, make_psf(0, 9, 30), borderType=cv.BORDER_REFLECT_101)
        soft, blocky = cv.GaussianBlur(photo, (0, 0), 2), jpeg(photo, 12)
        with patch('srlab.image.recommendations.grain_dose', return_value=(.4, 3.)) as trial:
            for name, rgb, method in (('soft', soft, 'learned'), ('shaken', shaken, 'deblur'), ('blocky', blocky, 'jpeg_ai')):
                with self.subTest(name):
                    self.assertEqual(analyze(rgb)['method'], method)
                    trial.assert_not_called()
            for sigma in (0, 9):
                with self.subTest(sigma=sigma):
                    trial.reset_mock()
                    self.assertEqual(analyze(phone_grain(photo, sigma))['method'], 'ml_denoise')
                    trial.assert_called_once()

    def test_flat_tiny_and_extreme_photos(self):
        for shape, value in (((90, 90, 3), 120), ((5, 7, 3), 120), ((30, 400, 3), 0), ((300, 30, 3), 255), ((1, 1, 3), 9)):
            with self.subTest(shape):
                got = analyze(np.full(shape, value, np.uint8))
                self.assertEqual((got['signals']['grain'], got['signals']['blockiness']), (0., 0.))
                self.assertNotIn(got['method'], ('denoise', 'ml_denoise', 'deblock', 'jpeg_ai'))

    def test_auto_applies_what_it_announces(self):
        f = BytesIO()
        rgb = phone_grain(self.clean, 5, .7)
        Image.fromarray(rgb).save(f, 'PNG')
        got = app.test_client().post('/api/restore', data={'image': (BytesIO(f.getvalue()), 'a.png'), 'method': 'auto', 'strength': '.55'})
        self.assertEqual(got.headers['X-Applied-Method'], 'ml_denoise')
        with Image.open(BytesIO(got.data)) as im:
            np.testing.assert_array_equal(np.array(im), restore_image(rgb, 'ml_denoise', analyze(rgb)['strength'], {}))


if __name__ == '__main__':
    unittest.main()
