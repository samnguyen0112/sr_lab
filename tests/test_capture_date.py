"""Results keep the day a photo was taken and nothing else about it."""
from io import BytesIO
import unittest

import numpy as np
from PIL import ExifTags, Image

from srlab.server.app import app

BASE, IFD = ExifTags.Base, ExifTags.IFD
TAKEN = '2019:05:04 08:07:06'


def photo(fmt='JPEG', main=None, details=None, exif=None):
    if exif is None:
        exif = Image.Exif()
        exif.update({BASE.Make: 'Apple', BASE.Orientation: 6} | (main or {}))
        exif[IFD.Exif] = {BASE.LensModel: 'lens'} | (details or {})
        exif[IFD.GPSInfo] = {1: 'N', 2: (10., 46., 0.), 3: 'E', 4: (106., 40., 0.)}
        exif = exif.tobytes()
    pixels = np.random.default_rng(1).integers(0, 256, (40, 60, 3), np.uint8)
    f = BytesIO()
    Image.fromarray(pixels).save(f, fmt, exif=exif)
    return f.getvalue()


def send(route, data, **fields):
    return app.test_client().post(route, data={'image': (BytesIO(data), 'a.jpg'), **fields})


def tags(data):
    image = Image.open(BytesIO(data))
    exif = image.getexif()
    main = {k: v for k, v in exif.items() if k != IFD.Exif}
    return main, dict(exif.get_ifd(IFD.Exif)), image


class CaptureDateTests(unittest.TestCase):
    def test_every_format_keeps_only_the_date(self):
        want = {BASE.DateTimeOriginal: TAKEN, BASE.OffsetTimeOriginal: '+07:00'}
        for fmt in ('JPEG', 'HEIF', 'PNG', 'WEBP'):
            source = photo(fmt, {BASE.DateTime: '2019:05:04 10:11:12'}, want)
            opened = send('/api/open', source).data
            for route, data, fields in (('/api/open', source, {}), ('/api/restore', source, {'method': 'detail'}),
                                        ('/api/restore', opened, {'method': 'detail'}),
                                        ('/api/upscale', source, {'method': 'sr_bicubic', 'scale': '2'})):
                with self.subTest(fmt=fmt, route=route, reopened=data is opened):
                    main, details, image = tags(send(route, data, **fields).data)
                    self.assertEqual((main, details), ({BASE.DateTime: '2019:05:04 10:11:12'}, want))
                    self.assertEqual(image.text, {'Creation Time': TAKEN})
                    self.assertGreater(image.height, image.width)  # turned upright once

    def test_photo_without_a_usable_date(self):
        for main, details in (({}, {}), ({BASE.DateTime: '0000:00:00 00:00:00'}, {BASE.DateTimeOriginal: 'khong ro'}),
                              ({}, {BASE.OffsetTimeOriginal: '+07:00'})):
            got_main, got_details, image = tags(send('/api/restore', photo('JPEG', main, details), method='detail').data)
            self.assertEqual((got_main, got_details, image.text), ({}, {}, {}))

    def test_edit_time_is_used_when_nothing_better_exists(self):
        main, details, image = tags(send('/api/restore', photo('JPEG', {BASE.DateTime: TAKEN}), method='detail').data)
        self.assertEqual((main, details, image.text), ({BASE.DateTime: TAKEN}, {}, {'Creation Time': TAKEN}))

    def test_damaged_metadata_does_not_stop_the_photo(self):
        good = photo('JPEG', {}, {BASE.DateTimeOriginal: TAKEN})
        at = good.index(b'Exif\0\0')+6
        for size in (12, 60, 120):
            with self.subTest(size=size):
                damaged = good[:at+8]+b'\xff'*size+good[at+8+size:]
                self.assertEqual(send('/api/restore', damaged, method='detail').status_code, 200)


if __name__ == '__main__':
    unittest.main()
