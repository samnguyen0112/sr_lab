"""Auto on pages of small print, whose strokes used to be taken for heavy grain."""
from io import BytesIO
import unittest

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deblur import make_psf
from recommendations import analyze, before_upscaling, is_print, page_noise

WORDS = ('Hop dong so 0471 co hieu luc tu ngay 08/10; ben B giao hang truoc 17 gio 30 tai kho so 9. '
         'Tong cong 14.350.000 dong, trong do phu cap an trua 780.000 va thuong 2.150.000. ')


def page(dark=False, size=12):
    paper, ink = ((28, 30, 34), (222, 224, 228)) if dark else ((255, 255, 255), (25, 25, 28))
    image = Image.new('RGB', (900, 640), paper)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size)
    for n, y in enumerate(range(16, 620, int(size*1.45))):
        draw.text((20, y), (WORDS*3)[n*7 % 60:][:140], fill=ink, font=font)
    return np.array(image)


def grainy(rgb, level):
    return np.clip(rgb+np.random.default_rng(3).normal(0, level, rgb.shape), 0, 255).astype(np.uint8)


def squeezed(rgb, quality):
    f = BytesIO()
    Image.fromarray(rgb).save(f, 'JPEG', quality=quality)
    return np.array(Image.open(f).convert('RGB'))


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = {'white': page(), 'dark': page(True)}

    def test_these_are_seen_as_pages(self):
        for name, rgb in self.pages.items():
            for seen in (rgb, grainy(rgb, 10), squeezed(rgb, 40)):
                self.assertTrue(is_print(cv.cvtColor(seen, cv.COLOR_RGB2GRAY)), name)

    def test_bricks_are_not_print(self):
        wall = np.full((480, 640), 120, np.uint8)
        for n, y in enumerate(range(0, 480, 14)):
            wall[y:y+2] = 200
            for x in range(n % 2*20, 640, 40):
                wall[y:y+14, x:x+2] = 200
        self.assertFalse(is_print(cv.GaussianBlur(wall, (0, 0), .7)))

    def test_a_clean_page_has_no_noise(self):
        for name, rgb in self.pages.items():
            with self.subTest(name):
                self.assertLess(page_noise(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)), .5)
                self.assertEqual(analyze(rgb)['method'], 'phone')
                self.assertEqual(before_upscaling(rgb)[0], '')

    def test_a_lightly_compressed_page_is_left_alone(self):
        for name, rgb in self.pages.items():
            self.assertEqual(analyze(squeezed(rgb, 95))['method'], 'phone', name)

    def test_noise_is_measured_beside_the_strokes(self):
        # Grey sees two thirds of noise that differs per colour. White paper hides half of it.
        for name, rgb in self.pages.items():
            for level in (5, 10):
                with self.subTest(name, level=level):
                    self.assertAlmostEqual(page_noise(cv.cvtColor(grainy(rgb, level), cv.COLOR_RGB2GRAY)), .67*level, delta=.12*level+.4)
            soft = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), (0, 0), 1.)
            self.assertLess(page_noise(soft), 2, name)  # soft print is not noise

    def test_the_strength_follows_the_damage(self):
        for name, rgb in self.pages.items():
            for damage, low, high in ((grainy(rgb, 5), .15, .3), (grainy(rgb, 10), .3, .5), (squeezed(rgb, 85), .15, .4), (squeezed(rgb, 30), .5, .7)):
                info = analyze(damage)
                with self.subTest(name, low=low):
                    self.assertEqual(info['method'], 'ml_denoise')
                    self.assertTrue(low <= info['strength'] <= high, info['strength'])

    def test_the_same_before_enlarging(self):
        for name, rgb in self.pages.items():
            for damage, low, high in ((grainy(rgb, 5), .15, .3), (grainy(rgb, 10), .3, .5), (squeezed(rgb, 70), .4, .7)):
                with self.subTest(name, low=low):
                    method, strength, _ = before_upscaling(damage)
                    self.assertEqual(method, 'ml_denoise')
                    self.assertTrue(low <= strength <= high, strength)

    def test_a_shaken_page_is_repaired_before_enlarging(self):
        for name, rgb in (('white', page(size=28)), ('dark', page(True, 28))):
            shaken = cv.filter2D(rgb, -1, make_psf(0, 5, 0), borderType=cv.BORDER_REPLICATE)
            with self.subTest(name):
                self.assertTrue(is_print(cv.cvtColor(shaken, cv.COLOR_RGB2GRAY)))
                self.assertEqual(before_upscaling(shaken)[0], 'deblur')
            self.assertEqual(before_upscaling(rgb)[0], '', name)


if __name__ == '__main__':
    unittest.main()
