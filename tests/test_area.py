"""Results kept only inside the marked area."""
from io import BytesIO
from pathlib import Path
import re
import unittest

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core.runtime import Cancelled, cancel, job, only, progress, step, tiles
from srlab.image.area import blend_area, read_area
from srlab.image.restore import METHODS, restore_image
from srlab.image.superres import grain_strength
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {'blur': 1.2, 'motion': 0., 'angle': 0.}


def png(array):
    f = BytesIO()
    Image.fromarray(array).save(f, 'PNG')
    f.seek(0)
    return f


class Upload:
    def __init__(self, stream):
        self.stream = stream


def disc(h, w, y, x, r):
    yy, xx = np.mgrid[:h, :w]
    return np.clip(255*(1.3-np.hypot(yy-y, xx-x)/r), 0, 255).astype(np.uint8)


class AreaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
            photo = np.array(im.convert('RGB'))
        # Two tiles each way, with an odd side for the packed network.
        big = photo[:371, :463].astype(float)
        cls.photo = np.clip(np.rint(big+np.random.default_rng(5).normal(0, 6, big.shape)), 0, 255).astype(np.uint8)
        cls.mask = disc(371, 463, 180, 330, 45)  # crosses a tile border

    def post(self, rgb, mask=None, **fields):
        data = {'image': (png(rgb), 'a.png'), **fields}
        if mask is not None:
            data['area'] = (mask if isinstance(mask, BytesIO) else png(mask), 'area.png')
        return app.test_client().post('/api/restore', data=data)

    def pixels(self, reply):
        self.assertEqual(reply.status_code, 200, reply.data[:300])
        with Image.open(BytesIO(reply.data)) as im:
            return np.array(im)

    def test_same_pixels_as_processing_the_whole_photo_then_blending(self):
        for method in METHODS:
            if method == 'face' and not (ROOT/'models_local/codeformer.onnx').is_file():
                continue
            with self.subTest(method):
                whole = restore_image(self.photo, method, .7, PARAMS, .5)
                with only(self.mask):
                    part = restore_image(self.photo, method, .7, PARAMS, .5)
                got = blend_area(self.photo, part, self.mask)
                np.testing.assert_array_equal(got, blend_area(self.photo, whole, self.mask))
                np.testing.assert_array_equal(got[self.mask == 0], self.photo[self.mask == 0])
                np.testing.assert_array_equal(got[self.mask == 255], whole[self.mask == 255])

    def test_grain_is_judged_by_the_whole_photo_without_moving_the_progress_bar(self):
        noise = cv.GaussianBlur(np.random.default_rng(3).normal(0, 1, (400, 700, 1)).astype(np.float32), (0, 0), .6)
        film = np.clip(110+noise[..., None]/noise.std()*8+np.zeros(3, np.float32), 0, 255).astype(np.uint8)
        needed, _ = grain_strength(film)
        self.assertGreater(needed, .2)
        with job('grain'), only(disc(400, 700, 30, 30, 10)):
            step(3, 9)
            self.assertEqual(grain_strength(film)[0], needed)
            self.assertEqual(progress('grain'), (3, 9))
            self.assertEqual(list(tiles(400, 700, 320)), [(0, 0)])
            cancel('grain')
            with self.assertRaises(Cancelled):
                grain_strength(film)

    def test_only_nearby_tiles_run_and_the_limit_ends_with_the_block(self):
        small = disc(1000, 1000, 100, 100, 40)
        with only(small):
            self.assertEqual(list(tiles(1000, 1000, 320)), [(0, 0)])
        with self.assertRaises(RuntimeError), only(small):
            raise RuntimeError
        self.assertEqual(len(list(tiles(1000, 1000, 320))), 16)

    def test_blend_is_soft_and_never_leaves_the_two_images(self):
        low, high = np.full((300, 90, 3), 40, np.uint8), np.full((300, 90, 3), 200, np.uint8)
        ramp = np.tile(np.linspace(0, 255, 90).astype(np.uint8), (300, 1))
        got = blend_area(low, high, ramp)[:, :, 0]
        self.assertTrue(np.all(np.diff(got[280].astype(int)) >= 0))
        self.assertLessEqual(np.diff(got[280].astype(int)).max(), 3)
        self.assertEqual((got[0, 0], got[0, -1]), (40, 200))
        self.assertTrue(np.all(low == 40), 'the input must stay unchanged')

    def test_server_keeps_everything_outside(self):
        rgb, mask = self.photo[:320, :460], disc(160, 230, 70, 90, 40)
        got = self.pixels(self.post(rgb, mask, method='ml_denoise', strength='.6'))
        full = read_area(Upload(png(mask)), 320, 460)
        self.assertEqual(full.shape, (320, 460))
        np.testing.assert_array_equal(got[full == 0], rgb[full == 0])
        self.assertGreater(np.mean(got[full == 255] != rgb[full == 255]), .5)
        whole = self.pixels(self.post(rgb, method='ml_denoise', strength='.6'))
        np.testing.assert_array_equal(got[full == 255], whole[full == 255])
        everything = self.pixels(self.post(rgb, np.full((160, 230), 255, np.uint8), method='ml_denoise', strength='.6'))
        np.testing.assert_array_equal(everything, whole)

    def test_transparency_and_thin_photos(self):
        rgba = np.dstack([self.photo[:90, :120], np.tile(np.arange(120, dtype=np.uint8), (90, 1))])
        got = self.pixels(self.post(rgba, disc(90, 120, 40, 50, 20), method='denoise', strength='.6'))
        np.testing.assert_array_equal(got[..., 3], rgba[..., 3])
        thin = self.photo[:3, :400]
        self.assertEqual(self.pixels(self.post(thin, np.full((3, 400), 255, np.uint8), method='denoise')).shape, thin.shape)

    def test_bad_marks_are_refused(self):
        rgb = self.photo[:120, :160]
        jpeg = BytesIO()
        Image.new('L', (160, 120), 255).save(jpeg, 'JPEG')
        jpeg.seek(0)
        for name, mask, word in (('empty', np.zeros((120, 160), np.uint8), 'Chưa chọn vùng'),
                                 ('other shape', np.full((160, 120), 255, np.uint8), 'không khớp'),
                                 ('too large', np.full((3000, 4000), 255, np.uint8), 'không khớp'),
                                 ('not PNG', jpeg, 'Không đọc được'), ('junk', BytesIO(b'x'), 'Không đọc được')):
            with self.subTest(name):
                got = self.post(rgb, mask, method='denoise')
                self.assertEqual(got.status_code, 400)
                self.assertIn(word, got.get_json()['error'])
        got = self.post(rgb, np.full((120, 160), 255, np.uint8), method='denoise', batch='b', item='1')
        self.assertEqual(got.status_code, 400)
        self.assertEqual(self.pixels(self.post(rgb, method='denoise')).shape, rgb.shape)

    def test_sizes_the_page_rounds_are_accepted(self):
        for w, h in ((4032, 3024), (3024, 4032), (1025, 1), (5000, 37), (1999, 1333), (4619, 3464)):
            k = min(1, 1024/max(w, h))
            mask = np.full((max(1, int(h*k+.5)), max(1, int(w*k+.5))), 255, np.uint8)
            with self.subTest((w, h)):
                self.assertEqual(read_area(Upload(png(mask)), h, w).shape, (h, w))

    def test_page_serves_the_tools(self):
        client = app.test_client()
        page = client.get('/').get_data(as_text=True)
        with client.get('/area.js') as reply:
            script = reply.get_data(as_text=True)
        self.assertIn('src="/area.js"', page)
        for name in set(re.findall(r'\$\("(\w+)"\)', script)):
            self.assertIn(f'id="{name}"', page)


if __name__ == '__main__':
    unittest.main()
