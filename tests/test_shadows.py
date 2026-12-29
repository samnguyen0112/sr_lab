"""Brightening dark places, and when Auto does it."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.core.runtime import only
from srlab.image.deblur import make_psf
from srlab.image.ffdnet import ffdnet_rgb
from srlab.image import recommendations
from srlab.image.recommendations import analyze
from srlab.image.restore import restore_image
from srlab.image.shadows import _parts, grain_step, lift_rgb, shadows_rgb
from srlab.image import superres
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]


def under(rgb, stops):
    """The same photo with less light, as the camera would have stored it."""
    return np.uint8(np.rint(255*((rgb/255.)**2.2*2.**-stops)**(1/2.2)))


def panels(*tones, h=400, w=200):
    return np.hstack([np.full((h, w, 3), tone, np.uint8) for tone in tones])


def phone_grain(rgb, sigma):
    z = cv.GaussianBlur(np.random.default_rng(5).normal(0, 1, rgb.shape[:2]).astype(np.float32), (0, 0), .8)
    return np.uint8(np.clip(np.rint(rgb+(z*sigma/z.std())[..., None]), 0, 255))


class ShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
            cls.photo = np.array(im.convert('RGB'))

    def test_dark_rises_while_black_and_bright_stay(self):
        out = lift_rgb(panels((3, 3, 3), (80, 80, 80), (210, 210, 210), (255, 255, 255)), .55)[200, 100::200, 0].astype(int)
        self.assertLessEqual(out[0], 4)
        self.assertGreater(out[1], 80+15)
        self.assertLess(out[1], 80+60)
        self.assertEqual(out[2:].tolist(), [210, 255])

    def test_stronger_means_brighter_and_zero_changes_nothing(self):
        dark = under(self.photo, 2)
        kept = dark.copy()
        means = [lift_rgb(dark, s).mean() for s in (0, .3, .6, 1.)]
        self.assertEqual(means, sorted(means))
        self.assertGreater(means[3], means[0]*1.4)
        for run in (lift_rgb, shadows_rgb):
            np.testing.assert_array_equal(run(dark, 0), dark)
            self.assertFalse(np.shares_memory(run(dark, 0), dark))
        np.testing.assert_array_equal(dark, kept)

    def test_order_of_tones_and_colour_are_kept(self):
        ramp = np.repeat(np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 60, 0), 3, 2)
        for strength in (.55, 1.):
            out = lift_rgb(ramp, strength)[30, :, 0].astype(int)
            self.assertGreaterEqual(np.diff(out).min(), -1)
        skin = lift_rgb(np.full((90, 90, 3), (96, 70, 56), np.uint8), .55)[45, 45].astype(float)
        self.assertGreater(skin[0], 110)
        self.assertAlmostEqual(skin[0]/skin[1], 96/70, delta=.08)
        self.assertAlmostEqual(skin[0]/skin[2], 96/56, delta=.16)

    def test_no_glow_along_a_strong_edge(self):
        out = lift_rgb(panels((60, 60, 60), (220, 220, 220), w=500), .55)[200, :, 0].astype(int)
        self.assertLessEqual(np.ptp(out[:498]), 6)
        self.assertLessEqual(np.ptp(out[502:]), 2)

    def test_brings_an_underexposed_photo_closer_to_the_well_lit_one(self):
        for stops in (2, 3):
            with self.subTest(stops):
                dark = under(self.photo, stops)
                got = analyze(dark)
                self.assertEqual(got['method'], 'shadows')
                out = restore_image(dark, 'shadows', got['strength'])
                self.assertGreater(_scores(self.photo, out, 8)['psnr'], _scores(self.photo, dark, 8)['psnr']+2)

    def test_grain_is_cleaned_before_it_gets_brighter(self):
        dark = panels((50, 45, 40), (75, 70, 68), (100, 90, 84), (62, 66, 80))
        grainy = phone_grain(dark, 5)
        self.assertEqual(grain_step(dark, .55), 0)
        self.assertGreaterEqual(grain_step(grainy, .55), .2)
        inside = np.s_[60:340, 260:340]
        cleaned, plain = shadows_rgb(grainy, .55)[inside], lift_rgb(grainy, .55)[inside]
        self.assertLess(cleaned.std(axis=(0, 1)).max(), .75*plain.std(axis=(0, 1)).max())
        self.assertAlmostEqual(cleaned.mean(), plain.mean(), delta=2)
        np.testing.assert_array_equal(shadows_rgb(dark, .55), lift_rgb(dark, .55))
        self.assertIn('hạt', analyze(grainy)['reason'])
        self.assertNotIn('hạt', analyze(dark)['reason'])

    def test_grain_is_measured_once(self):
        grainy = phone_grain(under(self.photo[:300, 100:400], 2), 9)
        with patch('srlab.image.superres._judge', wraps=superres._judge) as judge:
            grain_step(grainy, .65)
        judge.assert_called_once()
        # Auto leaves it to the brightening itself; only Analyse needs it for the explanation.
        with patch('srlab.image.shadows.grain_step', wraps=grain_step) as step:
            auto = restore_image(grainy, 'auto')
            step.assert_called_once()
            got = analyze(grainy)
            self.assertEqual(step.call_count, 2)
        np.testing.assert_array_equal(auto, restore_image(grainy, 'shadows', got['strength']))

    def test_light_brightening_cleans_all_the_grain_it_brings_out(self):
        dark = under(self.photo, 2)
        grainy = phone_grain(dark, 5)
        for strength in (.25, .4):
            with self.subTest(strength):
                level = grain_step(grainy, strength)
                self.assertGreater(level, 0)
                out = shadows_rgb(grainy, strength)
                np.testing.assert_array_equal(out, lift_rgb(grainy, strength, ffdnet_rgb(grainy, level)))
                ref = lift_rgb(dark, strength)
                half = lift_rgb(grainy, strength, ffdnet_rgb(grainy, level*strength/.55))
                self.assertGreater(_scores(ref, out, 4)['psnr'], _scores(ref, half, 4)['psnr'])

    def test_faint_grain_is_cleaned_only_as_far_as_it_shows(self):
        dark = under(self.photo, 2)
        ref = lift_rgb(dark, .65)

        def score(rgb, clean):
            return _scores(ref, clean, 4)['psnr']-_scores(ref, lift_rgb(rgb, .65), 4)['psnr']
        self.assertLessEqual(grain_step(dark, .65), .15)
        self.assertGreater(_scores(ref, shadows_rgb(dark, .65), 4)['ssim'], .97)
        levels = []
        for sigma in (3, 4, 9):  # faint, clear, and too strong for the trial to reach its end
            grainy = phone_grain(dark, sigma)
            levels.append(grain_step(grainy, .65))
            with self.subTest(sigma):
                self.assertGreater(score(grainy, shadows_rgb(grainy, .65)), .5)
        self.assertEqual(levels, sorted(levels))
        self.assertGreater(levels[-1], .5)
        self.assertEqual(grain_step(phone_grain(dark, 7), 0), 0)
        # Nothing gets brighter here, so there is nothing to bring out.
        self.assertEqual(grain_step(phone_grain(np.full((300, 300, 3), 215, np.uint8), 5), .65), 0)

    def test_grain_is_judged_where_it_gets_brighter(self):
        self.assertEqual(_parts(np.zeros((600, 640))), [np.s_[:, :]])
        lift = np.zeros((1300, 1000), np.float32)
        lift[1000:, :300], lift[330:600, 700:] = .6, .3
        parts = _parts(lift)
        self.assertEqual(len(parts), 4)
        self.assertIn(np.s_[960:1280, 0:320], parts)
        self.assertIn(np.s_[320:640, 640:960], parts)
        for h, w in ((3, 900), (900, 3), (321, 700)):
            self.assertTrue(all(np.zeros((h, w))[p].size for p in _parts(np.zeros((h, w)))))

    def test_a_marked_area_is_cleaned_as_the_whole_photo_is(self):
        grainy = phone_grain(under(self.photo, 2), 5)
        mask = np.zeros(grainy.shape[:2], bool)
        mask[20:60, 20:60] = True
        whole = grain_step(grainy, .65)
        with only(mask):
            self.assertEqual(grain_step(grainy, .65), whole)

    def test_auto_leaves_well_lit_photos_and_city_lights(self):
        night = np.full((640, 900, 3), 6, np.uint8)
        rng = np.random.default_rng(2)
        for y, x in zip(rng.integers(330, 600, 900), rng.integers(20, 880, 900)):
            cv.circle(night, (int(x), int(y)), 2, tuple(int(v) for v in rng.integers(60, 255, 3)), -1, cv.LINE_AA)
        for name, rgb in (('photo', self.photo), ('half a stop', under(self.photo, .5)), ('night', night),
                          ('black', np.zeros((200, 200, 3), np.uint8)), ('grey', np.full((200, 200, 3), 128, np.uint8))):
            with self.subTest(name):
                self.assertNotEqual(analyze(rgb)['method'], 'shadows')

    def test_a_face_is_dark_only_without_bright_spots(self):
        for faces, dark in (([(80., 110.)], True), ([(140., 190.), (70., 100.)], True), ([(80., 160.)], False),
                            ([(130., 170.)], False), ([], False), (None, False)):
            with self.subTest(faces), patch.object(recommendations, '_faces', return_value=faces):
                got = analyze(self.photo)
                self.assertEqual(got['method'] == 'shadows', dark)
                self.assertEqual(got['signals']['face_count'], None if faces is None else len(faces))

    def test_faces_away_from_the_centre_are_found(self):
        wide = np.full((512, 1700, 3), 150, np.uint8)
        wide[:, :512] = self.photo
        self.assertGreaterEqual(analyze(wide)['signals']['face_count'], 1)

    def test_shake_and_blur_are_repaired_first(self):
        small = cv.resize(self.photo, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        shaken = cv.filter2D(small, -1, make_psf(0, 9, 30), borderType=cv.BORDER_REFLECT_101)
        for rgb, method in ((shaken, 'deblur'), (cv.GaussianBlur(self.photo, (0, 0), 2), 'learned')):
            with self.subTest(method), patch.object(recommendations, '_faces', return_value=[(70., 100.)]):
                self.assertEqual(analyze(rgb)['method'], method)

    def test_any_shape(self):
        for shape in ((1, 1, 3), (1, 23, 3), (47, 1, 3), (2, 3, 3), (5, 1200, 3), (1100, 40, 3)):
            with self.subTest(shape):
                rgb = np.random.default_rng(4).integers(0, 256, size=shape, dtype=np.uint8)
                out = shadows_rgb(rgb, 1.)
                self.assertEqual((out.shape, out.dtype), (rgb.shape, np.uint8))

    def test_server_and_page(self):
        def send(route, **fields):
            f = BytesIO()
            Image.fromarray(under(self.photo, 2)).save(f, 'PNG')
            return app.test_client().post(route, data={'image': (BytesIO(f.getvalue()), 'a.png'), **fields})
        info = send('/api/analyze').get_json()
        self.assertEqual((info['method'], info['label']), ('shadows', 'Nâng vùng tối'))
        auto = send('/api/restore', method='auto', strength='.55')
        self.assertEqual(auto.headers['X-Applied-Method'], 'shadows')
        with Image.open(BytesIO(auto.data)) as im:
            np.testing.assert_array_equal(np.array(im), restore_image(under(self.photo, 2), 'shadows', info['strength']))
        # Not a restoration: there is no reference to score it against.
        self.assertEqual(send('/api/benchmark', methods='shadows').status_code, 400)
        with app.test_client().get('/main.js') as reply:
            script = reply.get_data(as_text=True)
        self.assertIn(' shadows:["Nâng vùng tối"', script)
        for name in ('presets', 'excludeBenchmark'):
            line = next(s for s in script.splitlines() if s.startswith(f'const {name}='))
            self.assertIn('"shadows"', line)


if __name__ == '__main__':
    unittest.main()
