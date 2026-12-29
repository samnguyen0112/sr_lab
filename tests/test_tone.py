"""Livelier light and colour, and when Auto uses it."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core import runtime
from srlab.image.recommendations import TONE_STRENGTH, analyze
from srlab.image.restore import restore_image
from srlab.image import tone
from srlab.image.tone import tone_rgb
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]


def lab(rgb):
    return cv.cvtColor((rgb/255).astype(np.float32), cv.COLOR_RGB2LAB)


def ramp(low, high, tint=(1, 1, 1), h=240, w=480):
    """Every brightness from low to high, evenly spread."""
    return np.uint8(np.rint(np.linspace(low, high, w)[None, :, None]*np.array(tint)*np.ones((h, 1, 1))))


class ToneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
            cls.photo = np.array(im.convert('RGB'))

    def test_zero_changes_nothing_and_any_size_works(self):
        out = tone_rgb(self.photo, 0)
        np.testing.assert_array_equal(out, self.photo)
        self.assertFalse(np.shares_memory(out, self.photo))
        kept = self.photo.copy()
        tone_rgb(self.photo, 1)
        np.testing.assert_array_equal(self.photo, kept)
        for shape in ((1, 1), (1, 900), (2, 5), (3, 3), (4, 700), (513, 7)):
            for value in (0, 128, 255):
                with self.subTest(shape=shape, value=value):
                    a = np.full((*shape, 3), value, np.uint8)
                    out = tone_rgb(a, .7)
                    self.assertEqual((out.shape, out.dtype), (a.shape, np.uint8))

    def test_hazy_photo_gets_brighter_and_uses_more_of_the_range(self):
        a = ramp(70, 170)
        means = []
        for strength in (.3, .7, 1.):
            row = tone_rgb(a, strength)[120, :, 0].astype(int)
            # Nothing dark may overtake something bright; one level is rounding.
            self.assertLessEqual((np.maximum.accumulate(row)-row).max(), 1)
            self.assertLess(row[0], 70)
            self.assertGreater(row[-1], 170)
            means.append(row.mean())
        self.assertEqual(means, sorted(means))
        self.assertGreater(means[0], a.mean())
        self.assertGreater(means[1], a.mean()+8)

    def test_night_scene_keeps_its_black_sky(self):
        rng = np.random.default_rng(1)
        a = np.uint8(np.clip(rng.normal(9, 1.5, (600, 800, 3)), 0, 255))
        a[380:520, 200:600] = (60, 50, 90)
        a[400:500:9, 210:590:7] = (250, 220, 160)
        out = tone_rgb(a, .7).astype(int)
        sky = np.s_[:360]
        self.assertLess(abs(out[sky]-a[sky]).mean(), 2)
        self.assertLess(out[sky].std(), 1.35*a[sky].std())

    def test_bright_photo_is_not_washed_out(self):
        a = np.full((400, 400, 3), 205, np.uint8)
        a[::8] = 40
        out = tone_rgb(a, .7).astype(int)
        self.assertLess(abs(out[4, 200]-205).max(), 14)
        self.assertGreaterEqual(int(out[4, 200, 0])-int(out[8, 200, 0]), 205-40-6)

    def test_grey_stays_grey_and_blue_stays_blue(self):
        out = tone_rgb(ramp(0, 255), .7).astype(int)
        self.assertLessEqual(np.ptp(out, axis=2).max(), 1)
        a = ramp(60, 250, (.35, .5, 1))
        before, after = lab(a)[120, 40:-40], lab(tone_rgb(a, 1.))[120, 40:-40]
        turn = np.degrees(np.arctan2(after[:, 2], after[:, 1])-np.arctan2(before[:, 2], before[:, 1]))
        self.assertLess(np.abs(turn).max(), 6)

    def test_skin_gains_less_colour_than_leaves(self):
        gain = []
        for patch_colour in ((196, 160, 140), (140, 168, 132)):
            a = ramp(30, 240)
            a[80:160, 200:280] = patch_colour
            before, after = (np.hypot(*lab(x)[120, 240, 1:]) for x in (a, tone_rgb(a, .7)))
            gain.append(after/before)
        self.assertGreater(gain[1], 1.1)
        self.assertLess(gain[0]-1, .6*(gain[1]-1))

    def test_large_photos_show_no_seams(self):
        a = np.vstack([self.photo, self.photo[::-1]])[:, :300]
        with patch.object(tone, '_STRIPE', 4096):
            whole = tone_rgb(a, .7).astype(int)
        self.assertLessEqual(abs(tone_rgb(a, .7).astype(int)-whole).max(), 1)

    def test_grain_in_dark_places_does_not_grow_with_the_light(self):
        clean = ramp(0, 210, h=600, w=600)
        clean[:, 60:220] = 48  # a dark wall in a photo that also has real black
        z = cv.GaussianBlur(np.random.default_rng(4).normal(0, 1, (600, 600)).astype(np.float32), (0, 0), .9)
        for sigma in (1.5, 3):
            grainy = np.uint8(np.clip(np.rint(clean+(z*sigma/z.std())[..., None]), 0, 255))
            wall = np.s_[100:500, 100:180]
            before = lab(grainy)[wall][..., 0]
            now = lab(tone_rgb(grainy, .7))[wall][..., 0]
            with patch.object(tone, '_QUIET', 0.):
                was = lab(tone_rgb(grainy, .7))[wall][..., 0]
            with self.subTest(sigma=sigma):
                self.assertGreater(was.std(), 1.35*before.std())
                self.assertLess(now.std(), 1.15*before.std())
                self.assertGreater(now.mean(), before.mean()+2)      # still brightened
                self.assertLess(abs(now.mean()-was.mean()), .3)     # and as much as before

    def test_holding_grain_back_does_not_dull_a_clean_photo(self):
        with patch.object(tone, '_QUIET', 0.):
            free = tone_rgb(self.photo, .7).astype(int)
        now = tone_rgb(self.photo, .7).astype(int)
        self.assertLess(abs(now-free).mean(), 1)
        self.assertLess(abs(now.mean()-free.mean()), .5)
        self.assertGreater(now.std(), .99*free.std())

    def test_can_be_stopped_between_stripes(self):
        a, real, seen = np.vstack([self.photo]*4), tone._into_range, []

        def then_stop(part):
            seen.append(runtime.progress('tone'))
            runtime.cancel('tone')
            return real(part)
        with patch.object(tone, '_into_range', then_stop):
            with self.assertRaises(runtime.Cancelled), runtime.job('tone'):
                tone_rgb(a, .7)
        self.assertEqual(seen, [(0, 2048)])  # the first of four stripes, and no more

    def test_auto_uses_it_when_nothing_is_wrong(self):
        info = analyze(self.photo)
        self.assertEqual((info['method'], info['label'], info['strength']), ('tone', 'Sáng & màu', TONE_STRENGTH))
        f = BytesIO()
        Image.fromarray(self.photo).save(f, 'PNG')
        for strength, applied in ((.55, .70), (.275, .35), (1., 1.)):
            with self.subTest(strength=strength):
                r = app.test_client().post('/api/restore', data={
                    'image': (BytesIO(f.getvalue()), 'a.png'), 'method': 'auto', 'strength': str(strength)})
                self.assertEqual(r.headers['X-Applied-Method'], 'tone')
                self.assertAlmostEqual(float(r.headers['X-Applied-Strength']), applied, places=3)
                with Image.open(BytesIO(r.data)) as im:
                    np.testing.assert_array_equal(np.array(im), restore_image(self.photo, 'tone', applied))
                self.assertGreater(float(r.headers['X-Changed']), .1)

    def test_auto_leaves_the_colours_of_pages_alone(self):
        page = np.full((900, 700, 3), (250, 248, 240), np.uint8)
        for y in range(40, 880, 26):
            cv.putText(page, 'Tool phuc hoi anh chay tren may', (30, y), cv.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2, cv.LINE_AA)
        with patch('srlab.image.recommendations._faces', return_value=[]):
            info = analyze(page)
        self.assertTrue(info['document'])
        self.assertNotEqual(info['method'], 'tone')

    def test_page_offers_it_but_does_not_score_it(self):
        with app.test_client().get('/main.js') as reply:
            script = reply.get_data(as_text=True)
        self.assertIn(' tone:["Sáng & màu"', script)
        for name in ('presets', 'excludeBenchmark'):
            line = next(s for s in script.splitlines() if s.startswith(f'const {name}='))
            self.assertIn('"tone"', line)


if __name__ == '__main__':
    unittest.main()
