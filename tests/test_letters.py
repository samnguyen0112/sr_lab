"""Blurred text: readable again, and left alone when it is sharp or not text."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from srlab.core import runtime
from srlab.image import letters
from srlab.image.letters import is_text, letters_rgb, measure, needs_letters
from srlab.image.recommendations import analyze
from srlab.image.restore import restore_image

LINES = ("Open the settings page and", "choose a folder for backup", "finished at 14:35 today",
         "two files were skipped", "check the whole list again", "write down what failed")


def page(ink, paper, h=480, w=900):
    a = np.full((h, w, 3), paper, np.uint8)
    for n, line in enumerate(LINES):
        cv.putText(a, line, (40, 80+68*n), cv.FONT_HERSHEY_DUPLEX, 1.5, ink, 2, cv.LINE_AA)
    return a


def photographed(a, blur, gain=1., seed=0):
    """Light adds up when out of focus, then the phone brightens and compresses it."""
    light = cv.GaussianBlur((a/255.)**2.2, (0, 0), blur)*gain
    noise = np.random.default_rng(seed).normal(0, 2, a.shape)
    return np.uint8(np.clip(255*np.clip(light, 0, 1)**(1/2.2)+noise, 0, 255))


def gray(a):
    return cv.cvtColor(a, cv.COLOR_RGB2GRAY)


def distance(a, b):
    return float(np.abs(a.astype(float)-b).mean())


SCREEN, PAPER = page((235, 235, 235), (40, 46, 58)), page((25, 25, 30), (225, 224, 220))


class LettersTests(unittest.TestCase):
    def test_strokes_come_back_on_dark_and_light_ground(self):
        for sharp, gain in ((SCREEN, 1.6), (PAPER, .95)):
            for blur in (3, 4):
                with self.subTest(gain=gain, blur=blur):
                    seen = photographed(sharp, blur, gain)
                    self.assertLess(distance(letters_rgb(seen, .55), sharp), .8*distance(seen, sharp))

    def test_no_rings_beside_the_letters(self):
        seen = photographed(SCREEN, 4, 1.6)
        out = gray(letters_rgb(seen, .55)).astype(int)
        ground = np.median(gray(seen))
        self.assertGreater(np.quantile(out, .002), ground-14)

    def test_sharp_pages_hardly_change(self):
        for sharp in (SCREEN, PAPER):
            self.assertFalse(needs_letters(gray(sharp)))
            self.assertLess(distance(letters_rgb(sharp, .55), sharp), 2.5)

    def test_blur_is_measured_and_grows_with_it(self):
        found = [measure(gray(photographed(PAPER, b, .95)))[0] for b in (2, 3.5, 5)]
        self.assertEqual(found, sorted(found))
        self.assertGreater(found[2], 1.4*found[0])
        self.assertEqual(measure(np.full((200, 300), 90, np.uint8)), (0., 0.))

    def test_size_strength_and_odd_shapes(self):
        seen = photographed(SCREEN, 4, 1.6)
        np.testing.assert_array_equal(letters_rgb(seen, 0), seen)
        for part in (seen[:201, :333], seen[:20, :500], seen[:9, :9], np.zeros((40, 40, 3), np.uint8)):
            out = restore_image(part, "letters", .55)
            self.assertEqual((out.shape, out.dtype), (part.shape, np.uint8))

    def test_tiles_leave_no_seam(self):
        seen = photographed(SCREEN, 4, 1.6)
        whole = letters_rgb(seen, .55).astype(int)
        with patch.object(letters, "_TILE", 97):
            self.assertLessEqual(np.abs(letters_rgb(seen, .55)-whole).max(), 2)

    def test_can_be_stopped(self):
        with runtime.job("letters-stop"):
            runtime.cancel("letters-stop")
            with self.assertRaises(runtime.Cancelled):
                letters_rgb(photographed(SCREEN, 4, 1.6), .55)

    def test_auto_picks_it_for_blurred_text_only(self):
        for sharp, gain in ((SCREEN, 1.6), (PAPER, .95)):
            choice = analyze(photographed(sharp, 4, gain))
            self.assertEqual((choice["method"], choice["strength"]), ("letters", .55))
            self.assertNotEqual(analyze(sharp)["method"], "letters")

    def test_small_print_is_left_alone_until_it_is_blurred(self):
        for sharp, gain in ((SCREEN, 1.6), (PAPER, .95)):
            for size in (.5, .3):
                small = cv.resize(sharp, None, fx=size, fy=size, interpolation=cv.INTER_AREA)
                self.assertGreater(is_text(gray(small)), 0)
                self.assertFalse(needs_letters(gray(small)))
            small = cv.resize(photographed(sharp, 5, gain), None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
            self.assertTrue(needs_letters(gray(small)))

    def test_rows_that_ran_together_still_count_as_text(self):
        seen = gray(photographed(SCREEN, 7, 2.4))
        self.assertAlmostEqual(is_text(seen), 50, delta=16)
        self.assertTrue(needs_letters(seen))

    def test_bricks_and_grass_are_not_text(self):
        wall = np.full((480, 900), 150, np.uint8)
        for y in range(0, 480, 40):
            wall[y:y+4] = 60
            for x in range(20*(y//40 % 2), 900, 90):
                wall[y:y+40, x:x+4] = 60
        grass = np.random.default_rng(1).normal(128, 50, (480, 900))
        for a in (wall, np.uint8(np.clip(cv.GaussianBlur(grass, (0, 0), 3)*3-256, 0, 255))):
            self.assertFalse(is_text(a))


if __name__ == "__main__":
    unittest.main()
