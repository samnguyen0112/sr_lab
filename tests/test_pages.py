"""Auto on pages of small print, whose strokes used to be taken for heavy grain."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from srlab.image import recommendations
from srlab.image.deblur import make_psf
from srlab.image.recommendations import analyze, before_upscaling, is_document, is_print, page_noise

WORDS = ('Hop dong so 0471 co hieu luc tu ngay 08/10; ben B giao hang truoc 17 gio 30 tai kho so 9. '
         'Tong cong 14.350.000 dong, trong do phu cap an trua 780.000 va thuong 2.150.000. ')


def page(dark=False, size=12):
    paper, ink = ((28, 30, 34), (222, 224, 228)) if dark else ((255, 255, 255), (25, 25, 28))
    image = Image.new('RGB', (900, 640), paper)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size)
    for n, y in enumerate(range(16, 620, int(size*1.45))):
        draw.text((20, y), (WORDS*3)[n*7 % 60:][:140], fill=ink, font=font)
    return np.array(image)


def table(size=16):
    image = Image.new('RGB', (900, 640), (255, 255, 255))
    draw, font, seen = ImageDraw.Draw(image), ImageFont.load_default(size), np.random.default_rng(0)
    for y in range(16, 610, int(size*1.45)):
        for x in range(20, 880, 110):
            draw.text((x, y), f'{seen.integers(10, 999)}.{seen.integers(0, 999):03d}', fill=(25, 25, 28), font=font)
    return np.array(image)


def turned(picture, degrees):
    h, w = picture.shape[:2]
    return cv.warpAffine(picture, cv.getRotationMatrix2D((w/2, h/2), degrees, 1), (w, h), borderMode=cv.BORDER_REPLICATE)


def from_aside(picture, by=.05):
    h, w = picture.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = np.float32([[w*by, h*by/2], [w*(1-by*.4), 0], [w, h], [0, h*(1-by)]])
    return cv.warpPerspective(picture, cv.getPerspectiveTransform(corners, moved), (w, h), borderMode=cv.BORDER_REPLICATE)


def bricks(wide=28, tall=10, joint=2):
    wall = np.full((960, 1280), 120, np.uint8)
    for n, y in enumerate(range(0, 960, tall)):
        wall[y:y+joint] = 200
        for x in range(n % 2*wide//2, 1280, wide):
            wall[y:y+tall, x:x+joint] = 200
    return cv.GaussianBlur(wall, (0, 0), .7)


def fence(rails, step=20, wide=6):
    seen = np.full((960, 1280), 70, np.uint8)
    for x in range(0, 1280, step):
        seen[:, x:x+wide] = 205
    for y in rails:
        seen[y:y+14] = 205
    return cv.GaussianBlur(seen, (0, 0), .7)


def tower(across, down, wide, tall, lit):
    seen, some = np.full((960, 1280), 18, np.uint8), np.random.default_rng(0)
    for y in range(4, 960, down):
        for x in range(4, 1280, across):
            if some.random() < lit:
                seen[y:y+tall, x:x+wide] = some.integers(150, 250)
    return cv.GaussianBlur(seen, (0, 0), .7)


def street_lights(count=8000):
    seen, some = np.full((960, 1280), 12, np.uint8), np.random.default_rng(0)
    for x, y, r, light in zip(some.integers(0, 1280, count), some.integers(0, 960, count), some.integers(1, 3, count), some.integers(120, 255, count)):
        cv.circle(seen, (int(x), int(y)), int(r), int(light), -1, cv.LINE_AA)
    return seen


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

    def test_a_page_turned_by_hand_is_still_a_page(self):
        for name, rgb in self.pages.items():
            for degrees in (-6, -4.5, -3, 3, 4.5, 6):
                for seen in (turned(rgb, degrees), grainy(turned(rgb, degrees), 10), squeezed(turned(rgb, degrees), 40),
                             from_aside(turned(rgb, degrees))):
                    with self.subTest(name, degrees=degrees):
                        self.assertTrue(is_print(cv.cvtColor(seen, cv.COLOR_RGB2GRAY)))

    def test_columns_of_numbers_are_a_page(self):
        # Their columns line up like the windows of a building.
        for degrees in (-2, 0, 2):
            self.assertTrue(is_print(cv.cvtColor(turned(table(), degrees), cv.COLOR_RGB2GRAY)), degrees)

    def test_walls_fences_and_city_lights_are_not_print_however_they_lean(self):
        # Every one of these gets past is_document, so only the gaps between lines can tell them from print.
        for name, seen in {'bricks': bricks(), 'larger bricks': bricks(34, 12), 'fence': fence(()), 'fence with rails': fence(range(60, 960, 130)),
                           'street lights': street_lights()}.items():
            for degrees in (-6, -4, -2, 0, 2, 4, 6):
                with self.subTest(name, degrees=degrees):
                    leaning = turned(seen, degrees)
                    self.assertTrue(is_document(leaning))
                    self.assertFalse(is_print(leaning))

    def test_straightening_does_not_take_lit_windows_for_print(self):
        # Rows of windows do have gaps between them. Unlike letters, they return in the same columns.
        for name, seen in {'some lit': tower(9, 14, 5, 7, .7), 'most lit': tower(10, 12, 5, 6, .9)}.items():
            for degrees in (-6, -5, 5, 6):
                for by in (0, .1):
                    with self.subTest(name, degrees=degrees, by=by):
                        leaning = from_aside(turned(seen, degrees), by)
                        self.assertTrue(is_document(leaning))
                        self.assertFalse(is_print(leaning))

    def test_a_strip_too_low_to_compare_columns_is_not_straightened(self):
        strip = turned(tower(9, 14, 5, 7, .7), 5)[400:500]
        self.assertTrue(is_document(strip))
        self.assertFalse(is_print(strip))

    def test_a_turned_clean_page_is_left_alone(self):
        for name, rgb in self.pages.items():
            for degrees in (-5, 4):
                with self.subTest(name, degrees=degrees):
                    seen = turned(rgb, degrees)
                    self.assertEqual(analyze(seen)['method'], 'phone')
                    self.assertEqual(before_upscaling(seen)[0], '')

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

    def test_analyze_checks_is_document_once(self):
        with Image.open(Path(__file__).resolve().parents[1]/'examples'/'nasa-astronaut.png') as im:
            photo = np.array(im.convert('RGB'))
        for name, rgb in (('page', self.pages['white']), ('photo', photo)):
            with self.subTest(name):
                with patch.object(recommendations, 'is_document', wraps=recommendations.is_document) as seen:
                    got = analyze(rgb)
                self.assertEqual(seen.call_count, 1)
                gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
                self.assertEqual(is_print(gray, document=is_document(gray)), is_print(gray))
                real_is_print = recommendations.is_print
                with patch.object(recommendations, 'is_print', side_effect=lambda g, *a, **kw: real_is_print(g, *a)):
                    want = analyze(rgb)
                self.assertEqual(got, want)


if __name__ == '__main__':
    unittest.main()
