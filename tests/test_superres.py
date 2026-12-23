"""×2/×4 super resolution: geometry, model integrity, API and benchmark."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

import learned
import superres
from app import app
from benchmark import _scores
from superres import SR_METHODS, upscale_rgb
from superres_bench import benchmark_sr, shrink

ROOT = Path(__file__).resolve().parents[1]


def photo():
    with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))[16:208, 160:352]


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
        full, native = superres._load(), learned._load()
        full.setInput(x)
        phases = full.forward()[0].reshape(3, 16, 23, 31).mean(1)
        native.setInput(x)
        np.testing.assert_allclose(phases + x[0], native.forward()[0], atol=2e-5)

    def test_tiles_have_no_seams(self):
        whole = superres._network(self.low, 4, 1., 320)
        tiled = superres._network(self.low, 4, 1., 19)
        self.assertLessEqual(cv.norm(whole, tiled, cv.NORM_INF), 1)

    def test_ai_is_sharper_and_half_strength_beats_bicubic(self):
        cubic = upscale_rgb(self.low, 4, 'sr_bicubic')
        half, full = (upscale_rgb(self.low, 4, strength=s) for s in (.5, 1.))
        self.assertGreater(_scores(self.ref, half, 8)['psnr'], _scores(self.ref, cubic, 8)['psnr'])
        edges = lambda a: np.abs(np.diff(a.astype(np.float32), axis=1)).mean()
        self.assertGreater(edges(full), 1.1*edges(cubic))

    def test_zero_strength_is_bicubic_and_threads_are_restored(self):
        threads = cv.getNumThreads()
        with patch.object(superres, '_load', side_effect=AssertionError):
            np.testing.assert_array_equal(upscale_rgb(self.low, 2, strength=0),
                                          upscale_rgb(self.low, 2, 'sr_bicubic'))
        upscale_rgb(self.low, 2)
        self.assertEqual(cv.getNumThreads(), threads)

    def test_limits_and_checksum(self):
        big = np.zeros((1600, 1600, 3), np.uint8)
        for args in ((self.low, 3), (self.low, 1), (self.low, 2, 'learned'), (self.low, 2, 'sr_ai', 1.1),
                     (self.low, 2, 'sr_ai', float('nan')), (big, 4), (self.low.astype(float), 2)):
            with self.assertRaises(ValueError):
                upscale_rgb(*args)
        with patch.object(Path, 'read_bytes', return_value=b'bad'), self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            superres._load()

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
        for scale in (2, 4):
            r = self.post('/api/upscale', rgba, scale=str(scale), method='sr_ai', strength='.5')
            self.assertEqual(r.status_code, 200, r.data[:300])
            with Image.open(BytesIO(r.data)) as im:
                self.assertEqual((im.size, im.mode), ((41*scale, 30*scale), 'RGBA'))
                self.assertEqual(im.getchannel('A').getextrema(), (90, 90))

    def test_invalid_requests(self):
        rgb = photo()[:30, :30]
        for args in ({}, {'scale': '1'}, {'scale': '3'}, {'scale': '2', 'method': 'learned'},
                     {'scale': '2', 'strength': 'nan'}, {'scale': '2', 'strength': 'x'}):
            with self.subTest(args=args):
                self.assertEqual(self.post('/api/upscale', rgb, **args).status_code, 400)

    def test_benchmark_route(self):
        r = self.post('/api/benchmark', photo(), scale='4', methods='sr_lanczos', degradation='sr_phone')
        self.assertEqual(r.status_code, 200, r.data[:300])
        self.assertEqual(r.get_json()['scale'], 4)
        self.assertEqual(self.post('/api/benchmark', photo(), scale='4', degradation='motion').status_code, 400)


if __name__ == '__main__':
    unittest.main()
