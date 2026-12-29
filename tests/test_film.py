"""Film grain: a look added after everything else."""
from io import BytesIO
import re
import unittest

import numpy as np
from PIL import Image

from srlab.core.runtime import Cancelled, cancel, job
from srlab.image.film import _STRIPE, film_grain
from srlab.server.app import app


def flat(level, h=600, w=700):
    return np.full((h, w, 3), level, np.uint8)


def shift(photo, amount):
    return film_grain(photo, amount).astype(float)-photo


class GrainTests(unittest.TestCase):
    def test_strongest_in_the_midtones_and_absent_in_pure_black_and_white(self):
        at = {level: shift(flat(level), .5).std() for level in (0, 25, 128, 230, 255)}
        self.assertEqual((at[0], at[255]), (0, 0))
        self.assertAlmostEqual(at[128], 12, delta=.4)
        self.assertLess(at[25], .8*at[128])
        self.assertLess(at[230], .8*at[128])

    def test_brightness_and_colour_stay(self):
        photo = flat(0)
        photo[:] = (150, 110, 80)
        moved = shift(photo, .4)  # strong grain would reach black and be cut off there
        self.assertLess(np.abs(moved.mean((0, 1))).max(), .4)
        self.assertLessEqual(np.abs(moved-moved[..., :1]).max(), 1)

    def test_no_seams_between_stripes(self):
        moved = shift(flat(128, 2*_STRIPE+40), .5)[..., 0]
        steps = np.abs(np.diff(moved, axis=0)).mean(1)
        for y in (_STRIPE, 2*_STRIPE):
            self.assertLess(abs(steps[y-1]-steps.mean()), 5*steps.std())
        rows = moved.std(1)
        self.assertGreater(rows.min(), .7*rows.mean())

    def test_same_photo_same_grain_and_larger_photos_larger_grain(self):
        photo = np.random.default_rng(2).integers(60, 200, (300, 400, 3), np.uint8)
        np.testing.assert_array_equal(film_grain(photo, .4), film_grain(photo, .4))
        np.testing.assert_array_equal(film_grain(photo, 0), photo)

        def coarse(side):  # neighbours alike means coarse grain
            g = shift(flat(128, 300, side), .5)[..., 0]
            return np.corrcoef(g[:, 1:].ravel(), g[:, :-1].ravel())[0, 1]
        self.assertGreater(coarse(6000), coarse(1000)+.3)

    def test_stops(self):
        cancel('film-stop')
        with job('film-stop'), self.assertRaises(Cancelled):
            film_grain(flat(128), .5)

    def test_smallest_photo(self):
        self.assertEqual(film_grain(flat(128, 1, 1), 1).shape, (1, 1, 3))


class RequestTests(unittest.TestCase):
    def send(self, route='restore', **fields):
        f = BytesIO()
        Image.fromarray(flat(120, 60, 80)).save(f, 'PNG')
        files = {'image': (BytesIO(f.getvalue()), 'a.png')}
        if fields.pop('marked', False):
            mask = np.zeros((60, 80), np.uint8)
            mask[:, :40] = 255
            m = BytesIO()
            Image.fromarray(mask).save(m, 'PNG')
            files['area'] = (BytesIO(m.getvalue()), 'area.png')
        reply = app.test_client().post('/api/'+route, data={**files, **fields})
        return reply, np.array(Image.open(BytesIO(reply.data))).astype(int)[..., :3] if reply.status_code == 200 else None

    def test_comes_after_repair_and_after_enlarging(self):
        for route, fields, size in (('restore', {'method': 'denoise'}, (60, 80)), ('upscale', {'method': 'sr_bicubic', 'scale': '2'}, (120, 160))):
            plain, grainy = self.send(route, **fields)[1], self.send(route, film='.5', **fields)[1]
            self.assertEqual(grainy.shape[:2], size)
            self.assertLess(plain.std(), .5)
            self.assertAlmostEqual(grainy.std(), 12, delta=1.5)

    def test_the_repair_is_judged_without_the_grain(self):
        self.assertEqual(self.send(method='denoise', film='1')[0].headers['X-Changed'], '0.0000')

    def test_stays_inside_the_marked_area(self):
        grainy = self.send(method='denoise', film='1', marked=True)[1]
        self.assertGreater(grainy[:, :20].std(), 10)
        np.testing.assert_array_equal(grainy[:, 60:], 120)

    def test_the_page_uses_every_id_once(self):
        # The slider once shared its id with an icon, and the page read the icon.
        page = app.test_client().get('/').get_data(as_text=True)
        ids = re.findall(r'\bid="([^"$]+)"', page)
        self.assertEqual([i for i in set(ids) if ids.count(i) > 1], [])
        self.assertIn('filmAmount', ids)

    def test_refuses_other_values(self):
        for value in ('-0.1', '1.5', 'nan', 'x'):
            self.assertEqual(self.send(method='denoise', film=value)[0].status_code, 400)


if __name__ == '__main__':
    unittest.main()
