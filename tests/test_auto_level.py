"""Denoise level of the AI network picked from the photo."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.image.recommendations import denoise_level
from srlab.image.restore import restore_image
from srlab.image.superres import upscale_rgb
from srlab.server.app import app


def grain(rgb, sigma):
    return np.clip(np.rint(rgb+np.random.default_rng(11).normal(0, sigma, rgb.shape)), 0, 255).astype(np.uint8)


def send(rgb, route='/api/upscale', **fields):
    f = BytesIO()
    Image.fromarray(rgb).save(f, 'PNG')
    f.seek(0)
    return app.test_client().post(route, data={'image': (f, 'a.png'), **fields})


def pixels(reply):
    with Image.open(BytesIO(reply.data)) as im:
        return np.array(im)


class AutoLevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(Path(__file__).resolve().parents[1]/'examples/nasa-astronaut.png') as im:
            cls.sharp = np.array(im.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS))
        y, x = np.mgrid[:240, :320]
        cls.smooth = np.dstack([60+x/4, 90+y/4, 150+x/8+y/8]).astype(np.uint8)
        cv.circle(cls.smooth, (160, 120), 60, (200, 180, 90), -1, cv.LINE_AA)

    def test_level_follows_grain_softness_and_texture(self):
        self.assertEqual(denoise_level(self.sharp), .25)
        self.assertEqual(denoise_level(grain(self.sharp, 6)), .5)
        for name, rgb in (('heavy grain', grain(self.sharp, 20)), ('soft', cv.GaussianBlur(self.sharp, (0, 0), 1.6)),
                          ('smooth', self.smooth), ('smooth with grain', grain(self.smooth, 6)),
                          ('flat', np.full((90, 90, 3), 120, np.uint8)), ('tiny', self.sharp[:5, :7])):
            with self.subTest(name):
                self.assertEqual(denoise_level(rgb), 1.)

    def test_only_a_few_levels_so_lists_do_not_prepare_a_network_per_photo(self):
        levels = {denoise_level(grain(self.sharp, s)) for s in np.linspace(0, 14, 15)}
        self.assertLessEqual(levels, {.25, .5, .75, 1.})

    def test_level_is_full_beyond_twice_the_size(self):
        for scale, level in ((1.5, .25), (2, .25), (2.1, 1.), (4, 1.)):
            self.assertEqual(denoise_level(self.sharp, scale), level)
        got = send(self.sharp, scale='3', denoise='auto')
        self.assertEqual(got.headers['X-Auto-Denoise'], '1')
        self.assertEqual(got.data, send(self.sharp, scale='3', denoise='1').data)
        report = send(self.sharp, '/api/benchmark', scale='4', methods='sr_ai', denoise='auto').get_json()
        self.assertEqual(report['denoise'], 1.)

    def test_auto_equals_choosing_the_level_by_hand(self):
        for route, fields, run in (
                ('/api/upscale', {'method': 'sr_ai', 'scale': '2', 'strength': '1'}, lambda d: upscale_rgb(self.sharp, 2, 'sr_ai', 1., d)),
                ('/api/restore', {'method': 'learned', 'strength': '1'}, lambda d: restore_image(self.sharp, 'learned', 1., {}, d))):
            with self.subTest(route):
                got = send(self.sharp, route, denoise='auto', **fields)
                self.assertEqual(got.headers['X-Auto-Denoise'], '0.25')
                np.testing.assert_array_equal(pixels(got), run(.25))
                self.assertFalse(np.array_equal(pixels(got), run(1.)))
                by_hand = send(self.sharp, route, denoise='0.25', **fields)
                self.assertNotIn('X-Auto-Denoise', by_hand.headers)
                self.assertEqual(by_hand.data, got.data)

    def test_full_level_after_a_first_step(self):
        # Sharpening a shaken photo leaves marks that the light network keeps.
        got = send(self.sharp, scale='2', denoise='auto', first='deblur', first_strength='.5', motion='5')
        self.assertEqual(got.headers['X-Applied-First'], 'deblur')
        self.assertNotIn('X-Auto-Denoise', got.headers)
        self.assertEqual(got.data, send(self.sharp, scale='2', denoise='1', first='deblur', first_strength='.5', motion='5').data)

    def test_methods_without_the_level_ignore_it(self):
        for route, fields in (('/api/upscale', {'scale': '2', 'method': 'sr_text'}), ('/api/upscale', {'scale': '2', 'method': 'sr_bicubic'}),
                              ('/api/restore', {'method': 'deblock'}), ('/api/restore', {'method': 'auto'})):
            with self.subTest(fields), patch('srlab.image.recommendations.denoise_level', side_effect=AssertionError):
                got = send(self.sharp, route, denoise='auto', **fields)
                self.assertEqual(got.status_code, 200)
                self.assertNotIn('X-Auto-Denoise', got.headers)
                self.assertEqual(got.data, send(self.sharp, route, **fields).data)

    def test_benchmark_picks_from_the_damaged_copy_and_reports_it(self):
        seen = []

        def note(rgb, scale=1):
            seen.append(rgb.shape[:2])
            return .5
        with patch('srlab.image.recommendations.denoise_level', note):
            for fields in ({'scale': '2', 'methods': 'sr_ai,sr_lanczos'}, {'methods': 'learned,deblock', 'degradation': 'jpeg'}):
                got = send(self.sharp, '/api/benchmark', denoise='auto', **fields).get_json()
                self.assertEqual(got['denoise'], .5)
                self.assertEqual(got['items'][1]['psnr'], send(self.sharp, '/api/benchmark', denoise='.5', **fields).get_json()['items'][1]['psnr'])
        self.assertEqual(seen, [(128, 128), (256, 256)])

    def test_default_stays_full_and_nonsense_is_refused(self):
        self.assertEqual(send(self.sharp, scale='2').data, send(self.sharp, scale='2', denoise='1').data)
        for value in ('AUTO', '', '2'):
            self.assertEqual(send(self.sharp, scale='2', denoise=value).status_code, 400)


if __name__ == '__main__':
    unittest.main()
