"""×2/×4 super resolution: geometry, model integrity, API and benchmark."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import learned
import runtime
import superres
from app import app
from benchmark import _scores
from recommendations import analyze
from superres import SR_METHODS, upscale_rgb
from superres_bench import benchmark_sr, shrink

ROOT = Path(__file__).resolve().parents[1]


def photo():
    with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))[16:208, 160:352]


def text_page(size=36, ink=(20, 20, 20), paper=(250, 248, 240)):
    im = Image.new('RGB', (640, 400), paper)
    draw, font = ImageDraw.Draw(im), ImageFont.load_default(size)
    for n in range(int(360/(1.5*size))):
        draw.text((20, 20+int(1.5*size*n)), 'Room 305 opens at 7:45, code K82M-5590-ZT'[n:], ink, font)
    return np.array(im)


class SuperResTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = photo()
        cls.low, _ = shrink(cls.ref, 4, 'sr_clean')

    def test_output_size_and_input_untouched(self):
        odd = self.low[:37, :45].copy()
        before = odd.copy()
        for scale in (2, 4):
            for method in SR_METHODS:
                with self.subTest(scale=scale, method=method):
                    out = upscale_rgb(odd, scale, method)
                    self.assertEqual((out.shape, out.dtype), ((37*scale, 45*scale, 3), np.uint8))
        np.testing.assert_array_equal(odd, before)
        for shape in ((1, 1, 3), (2, 9, 3), (3, 3, 3)):
            self.assertEqual(upscale_rgb(np.zeros(shape, np.uint8), 4).shape, (shape[0]*4, shape[1]*4, 3))

    def test_pixel_shuffle_order(self):
        phases = np.arange(48*2*3, dtype=np.float32).reshape(48, 2, 3)
        out = superres._arrange(phases, 4)
        for c, r, k, y, x in ((0, 0, 0, 0, 0), (1, 2, 3, 1, 2), (2, 3, 1, 0, 1)):
            self.assertEqual(out[4*y+r, 4*x+k, c], phases[16*c+4*r+k, y, x])
        np.testing.assert_allclose(superres._arrange(phases, 2),
                                   out.reshape(4, 2, 6, 2, 3).mean(axis=(1, 3)))

    def test_phases_agree_with_shipped_native_model(self):
        # Two separately exported graphs of one checkpoint: mean phase = 1× residual.
        x = np.random.default_rng(5).random((1, 3, 23, 31), dtype=np.float32)
        full, native = superres.load_network(), learned._load()
        phases = full(x)[0].reshape(3, 16, 23, 31).mean(1)
        np.testing.assert_allclose(phases + x[0], native(x)[0], atol=2e-5)

    def test_tiles_have_no_seams(self):
        whole = superres._network(self.low, 4, 1., tile=320)
        tiled = superres._network(self.low, 4, 1., tile=19)
        self.assertLessEqual(cv.norm(whole, tiled, cv.NORM_INF), 1)

    def test_mixed_weights_match_pytorch(self):
        # Computed with PyTorch from the official checkpoints, mixed as in the
        # authors' code: denoise × x4v3 + (1 − denoise) × wdn.
        x = np.random.default_rng(3).random((1, 3, 64, 96), dtype=np.float32)
        for denoise, want in zip((0., .3, 1.), [[-0.1467, -0.06157, 0.17897], [-0.18382, -0.36197, 0.2365], [-0.25418, -0.35963, 0.17872]]):
            got = superres.load_network(denoise)(x)[0, (0, 17, 40), (5, 32, 60), (7, 48, 90)]
            np.testing.assert_allclose(got, want, atol=1e-4)

    def test_less_denoising_keeps_more_grain(self):
        grain = np.random.default_rng(3).normal(128, 6, (48, 48, 1))
        grain = np.clip(np.rint(grain), 0, 255).astype(np.uint8).repeat(3, axis=2)
        left = [upscale_rgb(grain, 2, denoise=d)[16:-16, 16:-16].std() for d in (0., .5, 1.)]
        self.assertGreater(left[0], left[1])
        self.assertGreater(left[1], left[2])
        np.testing.assert_array_equal(upscale_rgb(grain, 2, 'sr_text', .5, 0), upscale_rgb(grain, 2, 'sr_text', .5))

    def test_default_needs_only_the_first_model(self):
        with patch.object(superres, 'MILD_MODEL', ROOT/'missing.onnx'):
            upscale_rgb(self.low, 2)
            with self.assertRaisesRegex(RuntimeError, 'Thiếu mô hình'):
                upscale_rgb(self.low, 2, denoise=.5)

    def test_ai_is_sharper_and_half_strength_beats_bicubic(self):
        cubic = upscale_rgb(self.low, 4, 'sr_bicubic')
        half, full = (upscale_rgb(self.low, 4, strength=s) for s in (.5, 1.))
        self.assertGreater(_scores(self.ref, half, 8)['psnr'], _scores(self.ref, cubic, 8)['psnr'])
        edges = lambda a: np.abs(np.diff(a.astype(np.float32), axis=1)).mean()
        self.assertGreater(edges(full), 1.1*edges(cubic))

    def test_zero_strength_is_bicubic_and_threads_are_restored(self):
        threads = cv.getNumThreads()
        with patch.object(superres, 'load_network', side_effect=AssertionError):
            np.testing.assert_array_equal(upscale_rgb(self.low, 2, strength=0),
                                          upscale_rgb(self.low, 2, 'sr_bicubic'))
        upscale_rgb(self.low, 2)
        self.assertEqual(cv.getNumThreads(), threads)

    def test_text_mode_beats_the_same_ai_blend_on_text(self):
        for scale, size in ((2, 20), (4, 36)):
            page = text_page(size)
            low, _ = shrink(page, scale, 'sr_clean')
            cubic, blend, text = (_scores(page, upscale_rgb(low, scale, m, .5), 8)
                                  for m in ('sr_bicubic', 'sr_ai', 'sr_text'))
            with self.subTest(scale=scale):
                self.assertGreater(text['psnr'], blend['psnr'])
                self.assertGreater(text['psnr'], cubic['psnr']+1)
                self.assertGreater(text['ssim'], cubic['ssim'])

    def test_text_mode_matches_the_input_without_copying_grain(self):
        low, _ = shrink(text_page(), 4, 'sr_clean')
        gap = lambda big, small: np.abs(cv.resize(big.astype(np.float32), small.shape[1::-1],
                                                  interpolation=cv.INTER_AREA)-small).mean()
        blend = upscale_rgb(low, 4, 'sr_ai', .5)
        self.assertLess(gap(superres._match_input(blend, low, 4), low), .5*gap(blend, low))
        grain = np.clip(np.rint(np.random.default_rng(3).normal(128, 3, (60, 60, 3))), 0, 255).astype(np.uint8)
        flat = np.full((240, 240, 3), 128, np.uint8)
        self.assertLess(superres._match_input(flat, grain, 4).std(), .5*grain.std())

    def test_text_mode_has_no_seams_and_needs_no_network_at_zero(self):
        low = shrink(text_page(), 2, 'sr_phone')[0]
        big = superres.interpolate(low, 2)
        whole = superres._match_input(big, low, 2)
        with patch.object(superres, 'TILE', 37):
            self.assertLessEqual(cv.norm(whole, superres._match_input(big, low, 2), cv.NORM_INF), 1)
        with patch.object(superres, 'load_network', side_effect=AssertionError):
            np.testing.assert_array_equal(upscale_rgb(low, 2, 'sr_text', 0), whole)
        runtime.cancel('text')
        with self.assertRaises(runtime.Cancelled), runtime.job('text'):
            superres._match_input(big, low, 2)

    def test_document_hint(self):
        for page in (text_page(), text_page(20), text_page(24, (230, 230, 235), (28, 30, 36))):
            self.assertTrue(analyze(page)['document'])
            self.assertTrue(analyze(shrink(page, 2, 'sr_phone')[0])['document'])
        with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
            whole = np.array(im.convert('RGB'))
        for other in (whole, photo(), np.full((200, 200, 3), 90, np.uint8), whole[:20, :20]):
            self.assertFalse(analyze(other)['document'])

    def test_limits_and_checksum(self):
        big = np.zeros((1600, 1600, 3), np.uint8)
        for args in ((self.low, 3), (self.low, 1), (self.low, 2, 'learned'), (self.low, 2, 'sr_ai', 1.1),
                     (self.low, 2, 'sr_ai', float('nan')), (self.low, 2, 'sr_ai', 1., -.1),
                     (self.low, 2, 'sr_ai', 1., float('nan')), (big, 4), (self.low.astype(float), 2)):
            with self.assertRaises(ValueError):
                upscale_rgb(*args)
        with patch.object(Path, 'read_bytes', return_value=b'bad'), self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            superres.load_network()
        superres.model_bytes(superres.MILD_MODEL, superres.MILD_SHA256)

    def test_benchmark_keeps_bicubic_baseline(self):
        for kind in ('sr_clean', 'sr_phone'):
            report = benchmark_sr(self.ref[:130, :131], ['sr_lanczos'], 4, 1., kind, upscale_rgb)
            self.assertEqual([i['method'] for i in report['items']], ['sr_bicubic', 'sr_lanczos'])
            self.assertEqual((report['reference'], report['degraded']),
                             ({'width': 128, 'height': 128}, {'width': 32, 'height': 32}))


class UpscaleApiTests(unittest.TestCase):
    def post(self, route, rgb, **fields):
        f = BytesIO()
        Image.fromarray(rgb).save(f, 'PNG')
        return app.test_client().post(route, data={'image': (BytesIO(f.getvalue()), 'a.png'), **fields})

    def test_upscale_returns_larger_png_and_keeps_alpha(self):
        rgb = photo()[:30, :41]
        rgba = np.dstack((rgb, np.full(rgb.shape[:2], 90, np.uint8)))
        for scale, method in ((2, 'sr_ai'), (4, 'sr_ai'), (4, 'sr_text')):
            r = self.post('/api/upscale', rgba, scale=str(scale), method=method, strength='.5')
            self.assertEqual(r.status_code, 200, r.data[:300])
            with Image.open(BytesIO(r.data)) as im:
                self.assertEqual((im.size, im.mode), ((41*scale, 30*scale), 'RGBA'))
                self.assertEqual(im.getchannel('A').getextrema(), (90, 90))

    def test_invalid_requests(self):
        rgb = photo()[:30, :30]
        for args in ({}, {'scale': '1'}, {'scale': '3'}, {'scale': '2', 'method': 'learned'},
                     {'scale': '2', 'strength': 'nan'}, {'scale': '2', 'strength': 'x'}, {'scale': '2', 'denoise': '1.2'}, {'scale': '2', 'denoise': 'x'}):
            with self.subTest(args=args):
                self.assertEqual(self.post('/api/upscale', rgb, **args).status_code, 400)

    def test_denoise_reaches_the_network(self):
        rgb = photo()[:40, :40]
        images = [self.post('/api/upscale', rgb, scale='2', **f).data for f in ({}, {'denoise': '1'}, {'denoise': '0'})]
        self.assertEqual(images[0], images[1])
        self.assertNotEqual(images[0], images[2])
        scores = [self.post('/api/benchmark', photo(), scale='2', methods='sr_ai', denoise=d).get_json()['items']
                  for d in '10']
        self.assertEqual(scores[0][0]['psnr'], scores[1][0]['psnr'])  # bicubic
        self.assertNotEqual(scores[0][1]['psnr'], scores[1][1]['psnr'])

    def test_benchmark_route(self):
        r = self.post('/api/benchmark', photo(), scale='4', methods='sr_text,sr_lanczos', degradation='sr_phone')
        self.assertEqual(r.status_code, 200, r.data[:300])
        self.assertEqual([i['method'] for i in r.get_json()['items']], ['sr_bicubic', 'sr_text', 'sr_lanczos'])
        self.assertEqual(r.get_json()['scale'], 4)
        self.assertEqual(self.post('/api/benchmark', photo(), scale='4', degradation='motion').status_code, 400)


if __name__ == '__main__':
    unittest.main()
