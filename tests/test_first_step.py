"""Restoration step before enlarging ×2 or ×4."""
from io import BytesIO
from pathlib import Path
import unittest
import warnings
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.core import runtime
from srlab.image.deblur import make_psf
from srlab.image import recommendations
from srlab.image.recommendations import analyze, before_upscaling
from srlab.image.restore import restore_image
from srlab.image.superres import _judge, _squares, grain, grain_strength, upscale_rgb
from srlab.server import app as server
from srlab.server.app import app


def png(rgb):
    f = BytesIO()
    Image.fromarray(rgb).save(f, 'PNG')
    return f.getvalue()


def send(rgb, route='/api/upscale', **fields):
    fields = {'method': 'sr_bicubic', 'scale': '2'} | fields
    return app.test_client().post(route, data={'image': (BytesIO(png(rgb)), 'a.png'), **fields})


def pixels(reply):
    with Image.open(BytesIO(reply.data)) as im:
        return np.array(im)


class FirstStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(Path(__file__).resolve().parents[1]/'examples/nasa-astronaut.png') as im:
            cls.ref = np.array(im.convert('RGB'))
        rng = np.random.default_rng(7)
        # Damage belongs to the small photo, as it left the camera.
        cls.sharp = cv.resize(cls.ref, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        cls.shaken = cv.filter2D(cls.sharp, -1, make_psf(0, 9, 30), borderType=cv.BORDER_REFLECT_101)
        cls.grainy = np.clip(cls.sharp+rng.normal(0, 18, cls.sharp.shape), 0, 255).astype(np.uint8)

    def test_auto_acts_only_on_shake_and_visible_grain(self):
        method, strength, params = before_upscaling(self.shaken)
        self.assertEqual((method, strength), ('deblur', .75))
        self.assertLessEqual(abs(params['motion']-9), 1)
        self.assertLessEqual(abs(params['angle']-30), 4)
        self.assertEqual(before_upscaling(self.grainy)[0], 'ml_denoise')
        soft = cv.GaussianBlur(self.sharp, (0, 0), 2)
        blocky = cv.imdecode(cv.imencode('.jpg', self.sharp, [cv.IMWRITE_JPEG_QUALITY, 30])[1], 1)
        for name, rgb in (('sharp', self.sharp), ('soft', soft), ('tiny', self.sharp[:9, :7])):
            with self.subTest(name):
                self.assertEqual(before_upscaling(rgb)[0], '')
        # Marks of heavy compression can pass for grain. Then cleaning them has to help.
        method, strength, params = before_upscaling(blocky)
        cleaned = restore_image(blocky, method, strength, params, 1.) if method else blocky
        now, plain = (_scores(self.ref, upscale_rgb(rgb, 2, 'sr_ai', .55, 1.), 8) for rgb in (cleaned, blocky))
        self.assertGreaterEqual(now['psnr'], plain['psnr'])
        self.assertGreaterEqual(now['ssim'], plain['ssim'])

    def test_fur_like_texture_is_not_wiped_out_with_the_grain(self):
        # The try-out never finds an end on fur or cloth: each step removes more of it.
        spots = _judge(_squares(self.grainy))[2]
        for level, left, needed in ((4., 4, .4), (7.2, 4, .6), (7.2, 1, .8)):  # the last one is all grain
            with self.subTest(level=level, left=left), patch('srlab.image.superres._judge', return_value=(level, .6, spots)), \
                    patch('srlab.image.superres._roughness', side_effect=np.linspace(10, left, 10)):
                self.assertAlmostEqual(grain_strength(self.grainy)[0], needed)

    def test_clumped_grain_is_cleaned_and_that_helps(self):
        rng = np.random.default_rng(5)
        clumps = cv.GaussianBlur(rng.normal(0, 1, self.sharp.shape[:2]).astype(np.float32), (0, 0), .7)
        film = np.clip(self.sharp+(clumps/clumps.std()*9)[..., None], 0, 255).astype(np.uint8)
        level, fineness = grain(film)
        self.assertGreater(level, 2.4)
        self.assertLess(fineness, .8)
        method, strength, params = before_upscaling(film)
        self.assertEqual((method, params), ('ml_denoise', {}))
        self.assertTrue(.4 <= strength <= .8, strength)
        cleaned = restore_image(film, method, strength, params, 1.)
        now = _scores(self.ref, upscale_rgb(cleaned, 2, 'sr_ai', .55, 1.), 8)['psnr']
        plain = _scores(self.ref, upscale_rgb(film, 2, 'sr_ai', .55, 1.), 8)['psnr']
        self.assertGreater(now, plain+.5)

    def test_small_lights_are_not_taken_for_grain(self):
        # An LED wall in a small, compressed photo. Cleaning it wiped the lights out.
        rng = np.random.default_rng(5)
        wall = np.zeros((300, 300, 3), np.float32)
        y, x = rng.integers(0, 300, (2, 10000))
        wall[y, x] = rng.uniform(45, 150, (10000, 1))
        glow = cv.GaussianBlur(rng.normal(0, 600, (300, 300, 1)).astype(np.float32), (0, 0), 40)
        wall = np.clip(cv.GaussianBlur(wall, (0, 0), .7)+60+glow[..., None], 0, 255).astype(np.uint8)
        wall = cv.imdecode(cv.imencode('.jpg', wall, [cv.IMWRITE_JPEG_QUALITY, 50])[1], 1)
        with patch('srlab.image.superres._LOPSIDED', 9):
            self.assertGreater(grain(wall)[0], 2.4)  # looks like grain but for its bright dots
        self.assertEqual(grain(wall), (0., 1.))
        self.assertEqual(before_upscaling(wall)[0], '')

    def test_grain_step_is_stronger_without_the_network_and_never_too_weak(self):
        with patch('srlab.image.superres.grain_strength', return_value=(0., 0.)):
            plain, half, full = (before_upscaling(self.grainy, ai)[1] for ai in (0., .5, 1.))
        self.assertGreater(plain, half)
        self.assertGreater(half, full)
        self.assertGreater(full, 0)
        needed, level = grain_strength(self.grainy)
        self.assertEqual(level, grain(self.grainy)[0])
        self.assertGreater(needed, half)
        self.assertEqual(before_upscaling(self.grainy, .5)[1], needed)
        # Bicubic never runs the network, whatever the slider says.
        for method, ai in (('sr_bicubic', 0.), ('sr_ai', .8)):
            with patch.object(server, 'restore_image', wraps=restore_image) as restore:
                self.assertEqual(send(self.grainy, method=method, strength='.8', first='auto').status_code, 200)
            self.assertAlmostEqual(restore.call_args.args[2], before_upscaling(self.grainy, ai)[1])

    def test_photos_with_no_place_to_judge_have_no_grain(self):
        # The trial for dots has nothing to look at when a photo is tiny or black.
        for shape, value in (((4, 4, 3), 128), ((3, 9, 3), 128), ((1, 1, 3), 200), ((40, 40, 3), 5)):
            with self.subTest(shape), warnings.catch_warnings(), \
                    patch('srlab.image.superres._grain', return_value=(25., 1., 1.)):  # as if the rest had found some
                warnings.simplefilter('error')
                self.assertEqual(grain(np.full(shape, value, np.uint8)), (0., 1.))
                self.assertEqual(grain_strength(np.full(shape, value, np.uint8))[0], 0.)

    def test_clean_page_of_text_is_not_called_grainy(self):
        page = np.full((240, 420, 3), 255, np.uint8)
        for y in range(10, 240, 9):
            cv.putText(page, 'Anh chup trang giay nhieu chu nho 0123456789 abcdefgh', (4, y), cv.FONT_HERSHEY_PLAIN, .6, (20, 20, 25), 1, cv.LINE_AA)
        noisy = np.clip(page+np.random.default_rng(3).normal(0, 16, page.shape), 0, 255).astype(np.uint8)
        # Force the estimate that dense text can produce; only the page itself differs.
        with patch.object(recommendations, '_noise', return_value=12.):
            self.assertEqual(before_upscaling(page)[0], '')
            self.assertEqual(before_upscaling(noisy)[0], 'ml_denoise')

    def test_shake_at_the_end_of_the_search_range_is_not_trusted(self):
        for length, sure in ((9, True), (30, False)):
            with patch.object(recommendations, 'estimate_motion', return_value=(length, 30, .97)):
                self.assertEqual(before_upscaling(self.shaken)[0], 'deblur' if sure else '')

    def test_evenly_soft_photo_is_not_called_shaken(self):
        # A spectrum match alone is not enough: edges along the path must stay crisper.
        soft = cv.GaussianBlur(self.ref, (0, 0), 2.2)
        with patch.object(recommendations, 'estimate_motion', return_value=(8, 0, .97)):
            self.assertFalse(analyze(soft)['motion']['sure'])
            self.assertEqual(before_upscaling(soft)[0], '')

    def test_chain_beats_enlarging_alone(self):
        for rgb, first, gain in ((self.shaken, 'deblur', 1.), (self.grainy, 'ml_denoise', .1)):
            with self.subTest(first):
                chained = send(rgb, method='sr_ai', strength='.55', first='auto')
                self.assertEqual(chained.headers['X-Applied-First'], first)
                plain = send(rgb, method='sr_ai', strength='.55')
                self.assertNotIn('X-Applied-First', plain.headers)
                a, b = (_scores(self.ref, pixels(r), 8)['psnr'] for r in (chained, plain))
                self.assertGreater(a, b+gain)

    def test_blurred_text_is_cleared_before_enlarging(self):
        from test_letters import SCREEN, photographed
        small = cv.resize(photographed(SCREEN, 5, 1.6), None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        self.assertEqual(before_upscaling(small)[:2], ('letters', .55))
        chained, plain = send(small, first='auto'), send(small)
        self.assertEqual(chained.headers['X-Applied-First'], 'letters')
        a, b = (np.abs(pixels(r).astype(float)-SCREEN).mean() for r in (chained, plain))
        self.assertLess(a, .85*b)
        self.assertEqual(before_upscaling(SCREEN)[0], '')

    def test_equals_running_both_steps_by_hand(self):
        got = send(self.shaken, first='deblur', first_strength='.6', motion='9', angle='30')
        by_hand = restore_image(self.shaken, 'deblur', .6, {'motion': 9., 'angle': 30.})
        np.testing.assert_array_equal(pixels(got), upscale_rgb(by_hand, 2, 'sr_bicubic'))
        self.assertEqual(got.headers['X-Applied-Motion'], '9,30')

    def test_nothing_to_do_equals_plain_enlarging(self):
        plain = send(self.sharp).data
        for fields in ({'first': 'auto'}, {'first': 'jpeg_ai', 'first_strength': '0'}):
            reply = send(self.sharp, **fields)
            self.assertEqual(reply.data, plain)
            self.assertNotIn('X-Applied-First', reply.headers)

    def test_bad_settings_and_oversized_photos_are_refused_first(self):
        for fields in ({'first': 'learned'}, {'first': 'deblur', 'first_strength': '2'}, {'first': 'deblur', 'motion': '99'}):
            self.assertEqual(send(self.sharp, **fields).status_code, 400, fields)
        with patch.object(server, 'restore_image') as restore, patch('srlab.image.superres.MAX_OUTPUT_PIXELS', 1000):
            self.assertEqual(send(self.sharp, first='jpeg_ai').status_code, 400)
            restore.assert_not_called()

    def test_progress_names_the_part_that_is_running(self):
        seen = []

        def watch(real):
            def call(*args):
                seen.append(app.test_client().get('/api/progress/j').get_json())
                return real(*args)
            return call
        with patch.object(server, 'restore_image', watch(restore_image)), patch.object(server, 'upscale_rgb', watch(upscale_rgb)):
            self.assertEqual(send(self.sharp, first='jpeg_ai', job='j').status_code, 200)
            self.assertEqual(send(self.sharp, job='j').status_code, 200)
        self.assertEqual([(s['stage'], s['stages'], s['done']) for s in seen], [(1, 2, 0), (2, 2, 0), (1, 1, 0)])
        self.assertEqual(runtime.current_stage('j'), (1, 1))

    def test_stop_during_the_first_step(self):
        def stop(rgb, *rest):
            runtime.cancel('k')
            return rgb
        with patch.object(server, 'restore_image', stop), patch.object(server, 'upscale_rgb') as upscale:
            self.assertEqual(send(self.sharp, first='jpeg_ai', job='k').status_code, 409)
            upscale.assert_not_called()


if __name__ == '__main__':
    unittest.main()
