"""×1.5 to ×4 super resolution: geometry, model integrity, API and benchmark."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from srlab.bench.benchmark import _scores
from srlab.bench.superres_bench import benchmark_sr, shrink
from srlab.core import runtime
from srlab.image import learned
from srlab.image.recommendations import analyze
from srlab.image import superres
from srlab.image.superres import SR_METHODS, upscale_rgb
from srlab.server.app import app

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

    def test_other_sizes_have_the_exact_number_of_pixels(self):
        odd = self.low[:37, :45]
        for scale, size in ((1.5, (56, 68)), (3, (111, 135)), (superres.SCREEN/2560, (56, 68)), (1.01, (37, 45))):
            for method in SR_METHODS:
                with self.subTest(scale=scale, method=method):
                    out = upscale_rgb(odd, scale, method, .5)
                    self.assertEqual((out.shape, out.dtype), ((*size, 3), np.uint8))
        for shape in ((1, 1, 3), (2, 9, 3), (3, 3, 3)):
            for scale in (1.5, 3):
                self.assertEqual(upscale_rgb(np.zeros(shape, np.uint8), scale).shape[:2],
                                 superres.output_size(*shape[:2], scale))

    def test_other_sizes_stay_aligned_and_beat_bicubic(self):
        # A shift of half a pixel would cost far more than the gain asked for here.
        for scale in (1.5, 3):
            report = benchmark_sr(self.ref, ['sr_ai', 'sr_text'], scale, .5, 'sr_phone', upscale_rgb)
            cubic, ai, text = (i['psnr'] for i in report['items'])
            with self.subTest(scale=scale):
                self.assertGreater(ai, cubic+.3)
                self.assertGreater(text, cubic+.3)

    def test_text_mode_at_other_sizes(self):
        for scale, size, gain in ((1.5, 18, 3), (3, 36, 2)):
            report = benchmark_sr(text_page(size), ['sr_text'], scale, .5, 'sr_clean', upscale_rgb)
            cubic, text = report['items']
            with self.subTest(scale=scale):
                self.assertGreater(text['psnr'], cubic['psnr']+gain)
                self.assertGreater(text['ssim'], cubic['ssim'])

    def test_other_sizes_at_zero_strength_need_no_network(self):
        with patch.object(superres, 'load_network', side_effect=AssertionError):
            np.testing.assert_array_equal(upscale_rgb(self.low, 1.5, strength=0),
                                          upscale_rgb(self.low, 1.5, 'sr_bicubic'))
            upscale_rgb(self.low, 3, 'sr_text', 0)

    def test_screen_size(self):
        for h, w in ((1920, 2560), (2560, 1440), (1000, 960), (3, 3839), (2160, 1920), (1707, 2561)):
            with self.subTest(size=(h, w)):
                scale = superres.screen_scale(h, w)
                self.assertTrue(1 < scale <= 4)
                self.assertEqual(max(superres.output_size(h, w, scale)), 3840)
        for size, why in (((2160, 3840), 'đã đủ cỡ 4K'), ((5000, 100), 'đã đủ cỡ 4K'), ((959, 700), 'quá nhỏ')):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, why):
                superres.screen_scale(*size)

    def test_size_limit_names_the_scale(self):
        superres.check_size(4000, 4000, 1.5)
        for scale, message in ((3, '×3 .* 4,4 megapixel'), (4, '×4 .* 2,5 megapixel')):
            with self.assertRaisesRegex(ValueError, message):
                superres.check_size(2200, 2200, scale)

    def test_benchmark_measures_any_scale(self):
        # Odd factors used to be able to lose one pixel between the two sizes.
        for scale in (1.5, 3, 3840/2340, 3840/3001, 3840/1777):
            report = benchmark_sr(self.ref[:131, :173], ['sr_lanczos'], scale, 1., 'sr_clean', upscale_rgb)
            with self.subTest(scale=scale):
                self.assertEqual(len(report['items']), 2)
                self.assertLessEqual(131-report['reference']['height'], scale)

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
            cubic, blend, text = (_scores(page, a, 8) for a in (
                upscale_rgb(low, scale, 'sr_bicubic'), superres._network(low, scale, .5), upscale_rgb(low, scale, 'sr_text', .5)))
            with self.subTest(scale=scale):
                self.assertGreater(text['psnr'], blend['psnr'])
                self.assertGreater(text['psnr'], cubic['psnr']+1)
                self.assertGreater(text['ssim'], cubic['ssim'])

    def test_text_mode_matches_the_input_without_copying_grain(self):
        low, _ = shrink(text_page(), 4, 'sr_clean')
        gap = lambda big, small: np.abs(cv.resize(big.astype(np.float32), small.shape[1::-1],
                                                  interpolation=cv.INTER_AREA)-small).mean()
        blend = superres._network(low, 4, .5)
        self.assertLess(gap(superres._match_input(blend, low, 4), low), .5*gap(blend, low))
        grain = np.clip(np.rint(np.random.default_rng(3).normal(128, 3, (60, 60, 3))), 0, 255).astype(np.uint8)
        flat = np.full((240, 240, 3), 128, np.uint8)
        self.assertLess(superres._match_input(flat, grain, 4).std(), .5*grain.std())

    def test_photo_matching_brings_back_detail_but_not_grain(self):
        # A network result that lost all fine texture, and one that only lost the grain.
        low = shrink(self.ref, 2, 'sr_clean')[0]
        soft = superres.interpolate(cv.GaussianBlur(low, (0, 0), 1), 2)
        noise = superres._noise_floor(soft, low, 2)
        fixed = superres._match_input(soft, low, 2, noise)
        self.assertGreater(_scores(self.ref, fixed, 8)['psnr'], _scores(self.ref, soft, 8)['psnr']+1)
        flat = np.full((160, 160, 3), 128, np.uint8)
        for sigma in (3, 6):
            grain = np.clip(np.rint(np.random.default_rng(3).normal(128, sigma, (80, 80, 3))), 0, 255).astype(np.uint8)
            noise = superres._noise_floor(flat, grain, 2)
            with self.subTest(sigma=sigma):
                self.assertGreater(noise, sigma)
                self.assertLess(superres._match_input(flat, grain, 2, noise).std(), .25*sigma)

    def test_grain_is_not_copied_back_when_black_areas_have_none(self):
        # Stage photo: grainy skin and wall, clean black below.
        clean = np.full((192, 192, 3), 150, np.uint8)
        clean[96:] = 24
        low = clean[::2, ::2].astype(np.float32)
        low[:48] += np.random.default_rng(3).normal(0, 6, (48, 96, 1))
        low = np.uint8(np.clip(np.rint(low), 0, 255))
        fixed = superres._match_input(clean, low, 2, superres._noise_floor(clean, low, 2))
        self.assertLess(fixed[:80].std(), 1.5)

    def test_field_of_small_lights_is_not_taken_for_grain(self):
        # The network keeps the lights but redraws them: that difference must be corrected.
        rng = np.random.default_rng(5)
        lights = np.zeros((256, 256, 3), np.float32)
        lights[::4, ::4] = rng.uniform(300, 1500, (64, 64, 3))
        lights[200:] = 0
        ref = np.uint8(np.clip(cv.GaussianBlur(lights, (0, 0), 1.1), 0, 255))
        low = shrink(ref, 2, 'sr_clean')[0]
        redrawn = np.uint8(np.clip(superres.interpolate(low, 2)*1.25, 0, 255))
        self.assertLess(superres._noise_floor(redrawn, low, 2), 2)
        with patch.object(superres, '_KEPT', 9.):
            self.assertGreater(superres._noise_floor(redrawn, low, 2), 2)

    def test_blank_areas_do_not_break_the_grain_estimate(self):
        for level in (0, 60):
            low = np.full((160, 200, 3), level, np.uint8)
            low[:, :60] = np.random.default_rng(1).integers(0, 256, (160, 60, 3))
            noise = superres._noise_floor(superres.interpolate(low, 2), low, 2)
            self.assertTrue(0 <= noise < 255)

    def test_photo_matching_keeps_soft_letters_sharp(self):
        # A sharp enlargement of a slightly soft photo is right, not a mistake to undo.
        page = text_page(30)
        soft = cv.GaussianBlur(page, (0, 0), .8)
        low = cv.resize(soft, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        drift = {}
        for blur in (.01, superres._SOFTNESS):
            with patch.object(superres, '_SOFTNESS', blur):
                noise = superres._noise_floor(page, low, 2)
                drift[blur] = -_scores(page, superres._match_input(page, low, 2, noise), 8)['psnr']
        self.assertLess(drift[superres._SOFTNESS], drift[.01]-1)

    def test_photo_matching_leaves_a_visible_jpeg_grid_out(self):
        low = shrink(self.ref, 2, 'sr_clean')[0]
        data = cv.imencode('.jpg', low, [cv.IMWRITE_JPEG_QUALITY, 30])[1]
        marked = cv.imdecode(data, 1)
        clean, blocky = (superres._noise_floor(superres.interpolate(a, 2), a, 2) for a in (low, marked))
        self.assertGreater(blocky, clean+1)

    def test_block_measure_is_weighted_right(self):
        # It counts percent, the noise floor grey levels. Taking less of it lets JPEG marks back in.
        low = shrink(self.ref, 2, 'sr_clean')[0]
        for quality in (None, 50, 30):
            seen = low if quality is None else cv.imdecode(cv.imencode('.jpg', low, [cv.IMWRITE_JPEG_QUALITY, quality])[1], 1)
            big, psnr = superres._network(seen, 2, .55), []
            for weight in (0., .3, superres._BLOCK_LEVELS):
                with patch.object(superres, '_BLOCK_LEVELS', weight):
                    fixed = superres._match_input(big, seen, 2, superres._noise_floor(big, seen, 2))
                psnr.append(_scores(self.ref, fixed, 8)['psnr'])
            with self.subTest(quality=quality):
                if quality is None:  # and a clean photo hardly loses detail to it
                    self.assertGreater(psnr[2], max(psnr)-.1)
                else:
                    self.assertGreater(psnr[2], psnr[0]+.05)
                    self.assertGreaterEqual(psnr[2], psnr[1])

    def test_ai_keeps_the_colours_and_detail_of_a_clean_photo(self):
        # Before the matching step the network alone lost to this by about 1 dB.
        for scale in (1.5, 2, 4):
            low = shrink(self.ref, scale, 'sr_clean')[0]
            network = superres._network(low, 4 if scale == 4 else 2, .5)
            if scale == 1.5:
                network = cv.resize(network, self.ref.shape[1::-1], interpolation=cv.INTER_AREA)
            with self.subTest(scale=scale):
                self.assertGreater(_scores(self.ref, upscale_rgb(low, scale, 'sr_ai', .5), 8)['psnr'],
                                   _scores(self.ref, network, 8)['psnr']+.3)

    def test_photo_matching_has_no_seams_and_can_be_stopped(self):
        low = shrink(self.ref, 2, 'sr_phone')[0]
        big = superres.interpolate(cv.GaussianBlur(low, (0, 0), 1), 2)
        whole = superres._match_input(big, low, 2, 1.5)
        with patch.object(superres, 'TILE', 37):
            self.assertLessEqual(cv.norm(whole, superres._match_input(big, low, 2, 1.5), cv.NORM_INF), 1)
        runtime.cancel('photo')
        with self.assertRaises(runtime.Cancelled), runtime.job('photo'):
            superres._match_input(big, low, 2, 1.5)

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
        for args in ((self.low, 4.1), (self.low, 1), (self.low, float('nan')), (self.low, 2, 'learned'), (self.low, 2, 'sr_ai', 1.1),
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
        for scale, method in ((2, 'sr_ai'), (4, 'sr_ai'), (4, 'sr_text'), (3, 'sr_ai')):
            r = self.post('/api/upscale', rgba, scale=str(scale), method=method, strength='.5')
            self.assertEqual(r.status_code, 200, r.data[:300])
            with Image.open(BytesIO(r.data)) as im:
                self.assertEqual((im.size, im.mode), ((41*scale, 30*scale), 'RGBA'))
                self.assertEqual(im.getchannel('A').getextrema(), (90, 90))

    def test_invalid_requests(self):
        rgb = photo()[:30, :30]
        for args in ({}, {'scale': '1'}, {'scale': '5'}, {'scale': '2.5'}, {'scale': '2', 'method': 'learned'},
                     {'scale': '2', 'strength': 'nan'}, {'scale': '2', 'strength': 'x'}, {'scale': '2', 'denoise': '1.2'}, {'scale': '2', 'denoise': 'x'}):
            with self.subTest(args=args):
                self.assertEqual(self.post('/api/upscale', rgb, **args).status_code, 400)

    def test_odd_scale_and_4k(self):
        rgb = photo()[:30, :41]
        r = self.post('/api/upscale', np.dstack((rgb, np.full(rgb.shape[:2], 90, np.uint8))), scale='1.5')
        self.assertIn('sr_ai-1.5x.png', r.headers['Content-Disposition'])
        with Image.open(BytesIO(r.data)) as im:
            self.assertEqual((im.size, im.mode), ((62, 45), 'RGBA'))
        r = self.post('/api/upscale', np.resize(rgb, (60, 1280, 3)), scale='4k', method='sr_bicubic')
        self.assertIn('sr_bicubic-4k.png', r.headers['Content-Disposition'])
        with Image.open(BytesIO(r.data)) as im:
            self.assertEqual(im.size, (3840, 180))
        for width, why in ((41, 'quá nhỏ'), (3840, 'đã đủ cỡ 4K')):
            r = self.post('/api/upscale', np.zeros((20, width, 3), np.uint8), scale='4k')
            self.assertEqual(r.status_code, 400)
            self.assertIn(why, r.get_json()['error'])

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
