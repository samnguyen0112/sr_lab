"""Phone photos: blur-aware Auto, HEIC/MPO/oversized input, progress and Stop."""
from io import BytesIO
from pathlib import Path
import re
from threading import Event, Thread
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core import engine
from srlab.core import runtime
from srlab.image import learned
from srlab.image.recommendations import _blur, analyze
from srlab.server.app import MAX_PIXELS, app

ROOT = Path(__file__).resolve().parents[1]


def photo():
    with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))


def encoded(image, fmt, **options):
    f = BytesIO()
    image.save(f, fmt, **options)
    return f.getvalue()


def post(route, data, name='IMG_1.HEIC', **fields):
    return app.test_client().post(route, data={'image': (BytesIO(data), name), **fields})


class AutoBlurTests(unittest.TestCase):
    def test_blurred_photos_go_to_learned_and_sharp_ones_do_not(self):
        sharp = photo()
        self.assertNotEqual(analyze(sharp)['method'], 'learned')
        for sigma in (1.5, 2, 3):
            with self.subTest(sigma=sigma):
                got = analyze(cv.GaussianBlur(sharp, (0, 0), sigma))
                self.assertEqual((got['method'], got['label']), ('learned', 'Phục hồi AI'))
                self.assertGreater(got['signals']['softness'], .8)

    def test_estimate_grows_with_blur(self):
        gray = cv.cvtColor(photo(), cv.COLOR_RGB2GRAY)
        values = [_blur(gray)] + [_blur(cv.GaussianBlur(gray, (0, 0), s)) for s in (1, 2, 3)]
        self.assertEqual(values, sorted(values))

    def test_sharp_subject_on_blurred_background_is_not_blurred(self):
        rgb = photo()
        mixed = cv.GaussianBlur(rgb, (0, 0), 3)
        mixed[:260, 150:350] = rgb[:260, 150:350]
        self.assertNotEqual(analyze(mixed)['method'], 'learned')

    def test_flat_image_has_no_estimate(self):
        self.assertIsNone(_blur(np.full((90, 90), 120, np.uint8)))

    def test_noise_still_wins_over_blur(self):
        soft = cv.GaussianBlur(photo(), (0, 0), 2).astype(np.float32)
        noisy = np.clip(soft + np.random.default_rng(1).normal(0, 14, soft.shape), 0, 255).astype(np.uint8)
        self.assertEqual(analyze(noisy)['method'], 'ml_denoise')


class OpenTests(unittest.TestCase):
    def test_heic_opens_upright_and_can_be_restored_directly(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways, as phones do for portrait shots
        stored = np.zeros((60, 90, 3), np.uint8)
        stored[:, :20, 0] = 255  # left edge as stored = top edge when upright
        # Raw EXIF bytes make the encoder write a rotation box, like an iPhone file.
        data = encoded(Image.fromarray(stored), 'HEIF', quality=95, exif=exif.tobytes())
        self.assertIn(b'irot', data)
        for route, fields in (('/api/open', {}), ('/api/restore', {'method': 'detail'})):
            with self.subTest(route=route):
                r = post(route, data, **fields)
                self.assertEqual(r.status_code, 200, r.data[:200])
                with Image.open(BytesIO(r.data)) as im:
                    self.assertEqual((im.format, im.size), ('PNG', (60, 90)))
                    self.assertGreater(im.getpixel((30, 5))[0], 200)
                    self.assertLess(im.getpixel((5, 60))[0], 50)

    def test_multi_picture_jpeg_uses_the_main_photo(self):
        main, extra = Image.fromarray(photo()[:64, :80]), Image.new('RGB', (20, 20))
        data = encoded(main, 'MPO', save_all=True, append_images=[extra])
        r = post('/api/restore', data, 'a.jpg', method='detail')
        self.assertEqual(r.status_code, 200, r.data[:200])
        with Image.open(BytesIO(r.data)) as im:
            self.assertEqual(im.size, (80, 64))

    def test_48_megapixels_are_shrunk_only_when_opening(self):
        data = encoded(Image.new('RGB', (8064, 6048), (90, 120, 80)), 'JPEG')
        self.assertEqual(post('/api/restore', data, 'a.jpg', method='detail').status_code, 400)
        r = post('/api/open', data, 'a.jpg')
        self.assertEqual(r.status_code, 200, r.data[:200])
        with Image.open(BytesIO(r.data)) as im:
            w, h = im.size
        self.assertLessEqual(w*h, MAX_PIXELS)
        self.assertGreater(w*h, .99*MAX_PIXELS)
        self.assertAlmostEqual(w/h, 8064/6048, places=3)

    def test_large_photo_is_shrunk_on_the_way_in_when_the_page_asks(self):
        # The page sends the file it was given, so the result must match the smaller photo it shows.
        tall = cv.resize(photo(), (4300, 5700), interpolation=cv.INTER_CUBIC)
        data = encoded(Image.fromarray(tall), 'JPEG', quality=90)
        self.assertEqual(post('/api/restore', data, 'a.jpg', method='deblock', strength='0').status_code, 400)
        with Image.open(BytesIO(post('/api/open', data, 'a.jpg').data)) as im:
            small = np.array(im)
        self.assertEqual(small.shape[:2], (4605, 3474))  # sizeFor(4300, 5700) in web/main.js gives the same
        box = (300, 500, 900, 1100)
        for fields, want in (({}, small), ({'crop': ','.join(map(str, box))}, small[500:1100, 300:900])):
            with self.subTest(fields):
                r = post('/api/restore', data, 'a.jpg', method='deblock', strength='0', shrink='1', **fields)
                self.assertEqual(r.status_code, 200, r.data[:200])
                with Image.open(BytesIO(r.data)) as im:
                    np.testing.assert_array_equal(np.array(im), want)

    def test_copy_for_the_screen_is_light_unless_transparent(self):
        rgb = Image.fromarray(photo())
        clear = rgb.copy()
        clear.putalpha(Image.linear_gradient('L').resize(rgb.size))
        for image, want in ((rgb, 'JPEG'), (clear, 'PNG')):
            r = post('/api/open', encoded(image, 'HEIF', quality=90), format='jpg')
            with self.subTest(want), Image.open(BytesIO(r.data)) as im:
                self.assertEqual((im.format, im.size), (want, rgb.size))

    def test_iphone_hands_over_the_original_photo(self):
        # Without image/* Safari re-encodes every HEIC as JPEG; without the names, older ones re-encode JPEG as HEIC.
        page = app.test_client().get('/').get_data(as_text=True)
        accept = re.search(r'id="file"[^>]*accept="([^"]*)"', page).group(1).split(',')
        self.assertLessEqual({'image/*', 'image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/heic', 'image/heif'}, set(accept))

    def test_normal_photo_keeps_every_pixel(self):
        r = post('/api/open', encoded(Image.fromarray(photo()), 'PNG'), 'a.png')
        with Image.open(BytesIO(r.data)) as im:
            np.testing.assert_array_equal(np.array(im), photo())

    def test_rejects_animation_and_extreme_sizes(self):
        frames = [Image.new('RGB', (9, 9), c) for c in ('red', 'blue')]
        gif = encoded(frames[0], 'WEBP', save_all=True, append_images=frames[1:])
        huge = encoded(Image.new('1', (12000, 9500)), 'PNG')
        for data in (gif, huge, b'\0\0\0\x18ftypheic' + b'\0'*200):
            self.assertEqual(post('/api/open', data).status_code, 400)


class JobTests(unittest.TestCase):
    def test_stop_before_start_and_after(self):
        client = app.test_client()
        data = encoded(Image.fromarray(photo()[:60, :60]), 'PNG')
        self.assertEqual(client.post('/api/cancel', data={'job': 'early'}).status_code, 204)
        r = post('/api/restore', data, 'a.png', method='learned', job='early')
        self.assertEqual((r.status_code, r.get_json()['error']), (409, 'Đã dừng xử lý.'))
        self.assertEqual(post('/api/restore', data, 'a.png', method='detail', job='next').status_code, 200)
        self.assertEqual(client.get('/api/progress/next').get_json(), {'done': 0, 'total': 0, 'stage': 1, 'stages': 1})

    def test_stop_while_tiles_are_running(self):
        rgb, started, go = photo(), Event(), Event()
        real, calls, outcome = engine.Network.__call__, [], []

        def slow(net, x):
            calls.append(1)
            if len(calls) == 2:
                started.set()
                go.wait(20)
            return real(net, x)

        def worker():
            try:
                with runtime.job('x'):
                    learned._fused_tiles(rgb, .5, tile=128)
            except runtime.Cancelled:
                outcome.append('cancelled')

        threads = cv.getNumThreads()
        with patch.object(engine.Network, '__call__', slow):
            t = Thread(target=worker)
            t.start()
            self.assertTrue(started.wait(20))
            self.assertEqual(runtime.progress('x'), (1, 16))
            runtime.cancel('x')
            go.set()
            t.join(20)
        self.assertEqual((outcome, len(calls)), (['cancelled'], 2))
        self.assertEqual(cv.getNumThreads(), threads)
        self.assertEqual(learned.learned_rgb(rgb[:40, :40], .5).shape, (40, 40, 3))  # gate was released

    def test_registry_stays_small(self):
        for n in range(200):
            runtime.cancel(f'job-{n}')
        self.assertLessEqual(len(runtime._jobs), runtime._MAX_JOBS)


if __name__ == '__main__':
    unittest.main()
