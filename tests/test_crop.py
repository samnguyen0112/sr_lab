"""Cutting out a part of the photo before restoring, enlarging or analysing it."""
from io import BytesIO
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import ExifTags, Image, ImageCms

from srlab.image.crop import MIN_SIDE, read_crop
from srlab.server import app as server
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]
BOX = (131, 40, 331, 200)  # x, y, x2, y2: 200 × 160 px around the face


def upload(array, kind='PNG', **keep):
    f = BytesIO()
    Image.fromarray(array).save(f, kind, **keep)
    f.seek(0)
    return f


class CropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
            cls.photo = np.array(im.convert('RGB'))
        x, y, x2, y2 = BOX
        cls.part = cls.photo[y:y2, x:x2]

    def post(self, route, image, crop=None, **fields):
        data = {'image': (image if isinstance(image, BytesIO) else upload(image), 'a.png'), **fields}
        if crop is not None:
            data['crop'] = crop if isinstance(crop, str) else ','.join(map(str, crop))
        return app.test_client().post('/api/'+route, data=data)

    def pixels(self, reply):
        self.assertEqual(reply.status_code, 200, reply.data[:300])
        with Image.open(BytesIO(reply.data)) as im:
            return np.array(im)

    def test_corners_are_checked(self):
        for box in ((0, 0, 100, 60), (84, 44, 100, 60), (0, 0, MIN_SIDE, MIN_SIDE), (3, 5, 90, 59)):
            with self.subTest(box):
                self.assertEqual(read_crop(','.join(map(str, box)), 60, 100), box)
        outside, small, broken = 'không nằm gọn', 'quá nhỏ', 'không hợp lệ'
        for text, word in (('0,0,101,60', outside), ('0,0,100,61', outside), ('100,0,100,60', outside), ('50,0,30,60', outside),
                           ('0,30,100,30', outside), ('0,50,100,20', outside), ('999999,0,999999,60', outside),
                           ('0,0,15,60', small), ('0,0,100,15', small), ('99,59,100,60', small),
                           ('-1,0,50,50', broken), ('0,0,50', broken), ('0,0,50,50,1', broken), ('0,0,50.5,50', broken),
                           ('0,0,5e1,50', broken), ('0, 0,50,50', broken), ('0,0,50,50\n', broken), ('٠,0,50,50', broken),
                           ('0,0,1234567,50', broken), ('nan,0,50,50', broken), ('', broken)):
            with self.subTest(text), self.assertRaisesRegex(ValueError, word):
                read_crop(text, 60, 100)
        # A photo thinner than the smallest cut can only keep that whole side.
        self.assertEqual(read_crop('10,0,60,3', 3, 400), (10, 0, 60, 3))
        with self.assertRaisesRegex(ValueError, small):
            read_crop('10,0,60,2', 3, 400)

    def test_every_route_refuses_a_bad_cut(self):
        for route in ('restore', 'upscale', 'analyze', 'benchmark'):
            for crop in ('0,0,9999,50', '', '10,10,12,12'):
                with self.subTest(route=route, crop=crop):
                    reply = self.post(route, self.photo, crop, scale='2' if route == 'upscale' else '1', strength='.5')
                    self.assertEqual(reply.status_code, 400)
                    self.assertRegex(reply.get_json()['error'], 'ùng cắt')

    def test_restoring_a_cut_equals_restoring_the_cut_out_photo(self):
        np.testing.assert_array_equal(self.pixels(self.post('restore', self.photo, BOX, method='denoise', strength='0')), self.part)
        for method in ('ml_denoise', 'auto', 'shadows', 'learned'):
            with self.subTest(method):
                got, want = (self.post('restore', image, crop, method=method, strength='.55', denoise='auto')
                             for image, crop in ((self.photo, BOX), (self.part, None)))
                np.testing.assert_array_equal(self.pixels(got), self.pixels(want))
                for name in ('X-Applied-Method', 'X-Applied-Strength', 'X-Auto-Denoise'):
                    self.assertEqual(got.headers.get(name), want.headers.get(name))

    def test_enlarging_a_cut(self):
        for scale, size in (('1.5', (300, 240)), ('2', (400, 320)), ('3', (600, 480)), ('4', (800, 640))):
            with self.subTest(scale):
                got = self.pixels(self.post('upscale', self.photo, BOX, method='sr_ai', scale=scale, strength='.55', first='auto', denoise='auto'))
                self.assertEqual(got.shape[1::-1], size)
                if scale == '2':
                    np.testing.assert_array_equal(got, self.pixels(self.post(
                        'upscale', self.part, method='sr_ai', scale=scale, strength='.55', first='auto', denoise='auto')))

    def test_4k_and_the_size_limit_follow_the_cut(self):
        large = np.zeros((3000, 4000, 3), np.uint8)
        large[..., 0], large[..., 1] = np.arange(4000)//16, np.arange(3000)[:, None]//12
        reply = self.post('upscale', large, scale='2', method='sr_bicubic')
        self.assertEqual(reply.status_code, 400)
        self.assertIn('10 megapixel', reply.get_json()['error'])
        got = self.pixels(self.post('upscale', large, (2000, 1000, 3200, 1900), scale='2', method='sr_bicubic'))
        self.assertEqual(got.shape, (1800, 2400, 3))
        self.assertAlmostEqual(int(got[900, 1200, 0]), 2600//16, delta=1)
        self.assertAlmostEqual(int(got[900, 1200, 1]), 1450//12, delta=1)
        # The whole photo is wider than 4K already, this part is not.
        self.assertEqual(self.post('upscale', large, scale='4k', method='sr_bicubic').status_code, 400)
        self.assertEqual(self.pixels(self.post('upscale', large, (0, 0, 1280, 720), scale='4k', method='sr_bicubic')).shape, (2160, 3840, 3))
        reply = self.post('upscale', large, (0, 0, 400, 300), scale='4k', method='sr_bicubic')
        self.assertIn('quá nhỏ', reply.get_json()['error'])

    def test_auto_sees_only_the_cut(self):
        # Half of the photo is grainy, the other half clean.
        half = self.photo.copy()
        noise = np.random.default_rng(3).normal(0, 18, half[:, :256].shape)
        half[:, :256] = np.clip(half[:, :256]+noise, 0, 255)
        for box in ((0, 0, 256, 512), (256, 0, 512, 512)):
            x, y, x2, y2 = box
            part = half[y:y2, x:x2]
            with self.subTest(box):
                got = self.post('analyze', half, box).get_json()
                self.assertEqual(got, self.post('analyze', part).get_json())
                self.assertEqual(got['method'] == 'ml_denoise', x == 0)
                with patch('srlab.image.recommendations.before_upscaling', return_value=('', 0., {})) as first, \
                        patch('srlab.image.recommendations.denoise_level', return_value=1.) as level:
                    self.assertEqual(self.post('upscale', half, box, scale='2', strength='.5', first='auto', denoise='auto').status_code, 200)
                for step in (first, level):
                    np.testing.assert_array_equal(step.call_args.args[0], part)
                grainy = self.post('upscale', half, box, scale='2', method='sr_bicubic', first='auto')
                self.assertEqual(grainy.headers.get('X-Applied-First'), 'ml_denoise' if x == 0 else None)

    def test_a_dark_cut_from_a_large_photo_is_brightened(self):
        # As soft as full-size phone photos are: too soft for a small photo, normal for a large one.
        soft = cv.GaussianBlur(self.photo, (0, 0), .75)
        for name, part, whole, alone in (('dark', (soft*.3).astype(np.uint8), 'shadows', 'learned'),
                                         ('bright', soft, 'learned', 'learned')):
            large = np.zeros((2050, 2000, 3), np.uint8)
            large[300:812, 200:712] = part
            for image, crop, method in ((large, (200, 300, 712, 812), whole), (part, None, alone),
                                        (part, (0, 0, 512, 512), alone)):
                with self.subTest(name, size=image.shape[:2], crop=crop):
                    self.assertEqual(self.post('analyze', image, crop).get_json()['method'], method)
                    reply = self.post('restore', image, crop, method='auto', strength='.55')
                    self.assertEqual(reply.headers['X-Applied-Method'], method)

    def test_transparency_profile_and_date_survive(self):
        alpha = np.random.default_rng(4).integers(0, 256, self.photo.shape[:2], dtype=np.uint8)
        exif = Image.Exif()
        exif[ExifTags.Base.DateTime] = '2024:05:06 07:08:09'
        exif[ExifTags.Base.Make] = 'Camera'
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        def photo():
            return upload(np.dstack([self.photo, alpha]), exif=exif, icc_profile=profile)
        x, y, x2, y2 = BOX
        for route, fields, k in (('restore', {'method': 'denoise'}, 1), ('upscale', {'method': 'sr_bicubic', 'scale': '2'}, 2)):
            with self.subTest(route):
                reply = self.post(route, photo(), BOX, strength='.5', **fields)
                got = self.pixels(reply)
                self.assertEqual(got.shape, (160*k, 200*k, 4))
                want = alpha[y:y2, x:x2]
                if k == 2:
                    want = cv.resize(want, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
                np.testing.assert_allclose(got[..., 3].astype(int), want.astype(int), atol=1)
                with Image.open(BytesIO(reply.data)) as im:
                    self.assertEqual(im.info['icc_profile'], profile)
                    self.assertEqual(im.info['Creation Time'], '2024:05:06 07:08:09')
                    self.assertEqual(im.getexif().get(ExifTags.Base.DateTime), '2024:05:06 07:08:09')
                    self.assertNotIn(ExifTags.Base.Make, im.getexif())

    def test_corners_count_in_the_upright_photo(self):
        # Phones store the sensor's view and a note to turn it; the page shows it turned.
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        wide = self.photo[:300]
        upright = np.rot90(wide, -1)
        got = self.pixels(self.post('restore', upload(wide, exif=exif), (20, 350, 220, 500), method='denoise', strength='0'))
        np.testing.assert_array_equal(got, upright[350:500, 20:220])

    def test_benchmark_uses_the_cut_as_reference(self):
        report = self.post('benchmark', self.photo, BOX, methods='denoise', degradation='noise', strength='.5').get_json()
        self.assertEqual((report['reference']['width'], report['reference']['height']), (200, 160))

    def test_not_for_photo_lists_or_together_with_a_marked_area(self):
        with patch.object(server, 'save') as save:
            for route, fields in (('restore', {}), ('upscale', {'scale': '2'})):
                with self.subTest(route):
                    reply = self.post(route, self.photo, BOX, batch='b', item='1', strength='.5', **fields)
                    self.assertEqual(reply.status_code, 400)
                    self.assertIn('danh sách', reply.get_json()['error'])
            save.assert_not_called()
        mask = upload(np.full((160, 200), 255, np.uint8))
        reply = self.post('restore', self.photo, BOX, method='denoise', area=(mask, 'area.png'))
        self.assertEqual(reply.status_code, 400)
        self.assertIn('một trong hai', reply.get_json()['error'])

    def test_page_serves_the_tools(self):
        client = app.test_client()
        page = client.get('/').get_data(as_text=True)
        with client.get('/crop.js') as reply:
            script = reply.get_data(as_text=True)
        self.assertIn('src="/crop.js"', page)
        self.assertIn(f'cropMin={MIN_SIDE};', script)
        for name in set(re.findall(r'\$\("(\w+)"\)', script)):
            self.assertIn(f'id="{name}"', page)


if __name__ == '__main__':
    unittest.main()
