"""Straight camera-shake estimation and its use by Auto."""
from io import BytesIO
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np
from PIL import Image

from app import app
from benchmark import _scores
from deblur import make_psf
from motion import estimate_motion
from recommendations import analyze, resolve_auto

ROOT = Path(__file__).resolve().parents[1]


def photo():
    with Image.open(ROOT/'examples/nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))


def shaken(rgb, length, angle):
    """Shake, sensor noise and JPEG, as in a saved phone photo."""
    out = cv.filter2D(rgb, -1, make_psf(0, length, angle), borderType=cv.BORDER_REFLECT_101)
    out = np.clip(np.rint(out + np.random.default_rng(4).normal(0, 2, out.shape)), 0, 255).astype(np.uint8)
    data = cv.imencode('.jpg', cv.cvtColor(out, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 85])[1]
    return cv.cvtColor(cv.imdecode(data, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = photo()

    def test_finds_length_and_angle(self):
        for length, angle in ((6, 20), (9, 0), (9, 90), (12, 45), (15, 120), (25, 160)):
            with self.subTest(length=length, angle=angle):
                got = estimate_motion(cv.cvtColor(shaken(self.ref, length, angle), cv.COLOR_RGB2GRAY))
                off = abs(got[1]-angle) % 180
                self.assertLessEqual(abs(got[0]-length), 1)
                self.assertLessEqual(min(off, 180-off), 4)
                self.assertGreater(got[2], .8)

    def test_other_photos_are_not_called_shaken(self):
        stripes = np.uint8(127 + 90*np.sin(np.arange(300)[:, None]*2*np.pi/12)*np.ones((1, 300)))
        cases = {'sharp': self.ref, 'gaussian': cv.GaussianBlur(self.ref, (0, 0), 2),
                 'stripes': np.dstack([stripes]*3)}
        for name, rgb in cases.items():
            with self.subTest(name):
                motion = analyze(rgb)['motion']
                self.assertFalse(motion and motion['sure'])

    def test_small_or_flat_images_give_no_answer(self):
        self.assertIsNone(estimate_motion(np.full((300, 300), 90, np.uint8)))
        self.assertIsNone(estimate_motion(np.zeros((100, 400), np.uint8)))

    def test_auto_deblurs_with_the_estimate_and_gains(self):
        low = shaken(self.ref, 11, 35)
        method, strength, params = resolve_auto(low, .55, {'blur': 1.2, 'motion': 0., 'angle': 0.})
        self.assertEqual(method, 'deblur')
        self.assertAlmostEqual(strength, .75)
        self.assertLessEqual(abs(params['motion']-11), 1)
        f = BytesIO()
        Image.fromarray(low).save(f, 'PNG')
        r = app.test_client().post('/api/restore', data={'image': (BytesIO(f.getvalue()), 'a.png'), 'method': 'auto'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers['X-Applied-Motion'], f"{params['motion']:g},{params['angle']:g}")
        with Image.open(BytesIO(r.data)) as im:
            out = np.array(im)
        self.assertGreater(_scores(self.ref, out, 8)['psnr'], _scores(self.ref, low, 8)['psnr'] + 2)


if __name__ == '__main__':
    unittest.main()
