"""Flicker removal: what it must fix and what it must leave alone."""
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

from srlab.core import runtime
from srlab.video import deflicker
from srlab.video.deflicker import measure

ROOT = Path(__file__).resolve().parents[1]
PHOTO = cv.cvtColor(cv.imdecode(np.fromfile(ROOT/'examples/nasa-astronaut.png', np.uint8), 1), cv.COLOR_BGR2RGB)
H, W, N = 144, 192, 40


def pan(x0=60, y0=40, n=N, step=2):
    return [PHOTO[y0+i:y0+i+H, x0+step*i:x0+step*i+W].copy() for i in range(n)]


def lit(frames, light, seed=0):
    """Multiply every frame by light(i), a number or one value per row, and add grain."""
    r = np.random.default_rng(seed)
    out = []
    for i, frame in enumerate(frames):
        level = np.broadcast_to(np.asarray(light(i), float), (H,))[:, None, None]
        out.append(np.uint8(np.clip(np.rint(frame*level+r.normal(0, 1.5, frame.shape)), 0, 255)))
    return out


def fixed(frames):
    light = measure(iter(frames))
    return [light(i, f) for i, f in enumerate(frames)], light


def psnr(a, b):
    return 10*np.log10(65025/np.mean((np.float32(a)-np.float32(b))**2))


def bands(i):
    return 1+.12*np.sin(2*np.pi*(np.arange(H)/85+i/3.1))


class FlickerTests(unittest.TestCase):
    def setUp(self):
        self.clean = pan()
        self.jumps = np.random.default_rng(3).normal(1, .07, N)

    def test_jumping_exposure_is_evened_out(self):
        bad = lit(self.clean, lambda i: self.jumps[i])
        out, light = fixed(bad)
        self.assertGreater(psnr(out, self.clean), psnr(bad, self.clean)+4)
        self.assertGreater(light.amount, .03)

    def test_moving_bands_are_removed_in_both_orientations(self):
        bad = lit(self.clean, bands)
        for turned in (False, True):
            with self.subTest(turned=turned):
                turn = (lambda f: np.ascontiguousarray(f.transpose(1, 0, 2))) if turned else (lambda f: f)
                out, light = fixed([turn(f) for f in bad])
                rows, columns = light._gains[0].shape[1:3]
                self.assertEqual((rows > 1, columns > 1), (not turned, turned))
                self.assertGreater(psnr(out, [turn(f) for f in self.clean]), psnr(bad, self.clean)+6)

    def test_bands_on_a_blank_wall_are_not_taken_for_motion(self):
        wall = [np.full((H, W, 3), 150, np.uint8)]*N
        bad = lit(wall, bands)
        self.assertGreater(psnr(fixed(bad)[0], wall), psnr(bad, wall)+5)

    def test_one_lamp_in_a_corner_is_corrected_there_only(self):
        y, x = np.mgrid[:H, :W]
        near = np.exp(-((x-30)**2+(y-30)**2)/(2*45**2))[..., None]
        bad = [np.uint8(np.clip(f*(1+(j-1)*2.5*near), 0, 255)) for f, j in zip(self.clean, self.jumps)]
        out, light = fixed(bad)
        self.assertEqual(len(light._gains), 2)
        self.assertGreater(psnr(out, self.clean), psnr(bad, self.clean)+3)
        far = np.s_[100:, 130:]
        self.assertLess(float(np.mean([np.abs(np.int16(a[far])-np.int16(b[far])).mean() for a, b in zip(out, self.clean)])), 1.5)

    def test_strong_flicker_is_not_taken_for_a_light_switch(self):
        light = self.jumps*np.where(np.arange(N) % 7 < 3, .75, 1.)
        bad = lit(self.clean, lambda i: light[i])
        follow = deflicker._Follower()
        self.assertEqual(deflicker._breaks([link for link in map(follow, bad) if link]), [0, N])

    def test_steady_clip_stays_as_it_is(self):
        good = lit(self.clean, lambda i: 1)
        out, light = fixed(good)
        self.assertLess(light.amount, .01)
        self.assertLess(float(np.abs(np.int16(out)-np.int16(good)).mean()), .6)

    def test_something_passing_by_is_not_mistaken_for_light(self):
        frames = pan(step=0)
        for i, frame in enumerate(frames):
            left = 6*i-50
            frame[20:, max(0, left):max(0, left+60)] = 235
        good = lit(frames, lambda i: 1)
        out, _ = fixed(good)
        self.assertLess(float(np.abs(np.int16(out)-np.int16(good)).mean()), 1.)

    def test_slow_change_and_light_switch_survive(self):
        for name, light in (('ramp', lambda i: .6+.4*i/(N-1)), ('switch', lambda i: .6 if i < 20 else 1.)):
            with self.subTest(name):
                good = lit(self.clean, light)
                out, _ = fixed(good)
                means = np.array([[f.mean() for f in clip] for clip in (good, out)])
                self.assertLess(float(np.abs(means[0]-means[1]).max()), 2.5)

    def test_nothing_is_averaged_across_a_scene_cut(self):
        good = lit(pan(n=20)+[np.ascontiguousarray(f[::-1])//2 for f in pan(300, 250, 20, 0)], lambda i: 1)
        out, _ = fixed(good)
        for i in (18, 19, 20, 21):
            self.assertLess(float(np.abs(np.int16(out[i])-np.int16(good[i])).mean()), 1.)

    def test_clipped_white_stays_white(self):
        frames = [f.copy() for f in self.clean]
        for f in frames:
            f[:40] = 255
        out, _ = fixed([np.uint8(np.clip(f*1.6*g, 0, 255)) for f, g in zip(frames, self.jumps)])
        self.assertGreaterEqual(min(int(f[5:30].min()) for f in out), 254)

    def test_short_dark_and_tiny_clips(self):
        for n in (1, 2, 3):
            self.assertEqual(len(fixed(self.clean[:n])[0]), n)
        black = [np.zeros((H, W, 3), np.uint8)]*5
        np.testing.assert_array_equal(fixed(black)[0], black)
        self.assertEqual(fixed([f[:20, :24] for f in self.clean[:6]])[0][3].shape, (20, 24, 3))

    def test_stop_works_while_the_light_curves_are_summed(self):
        links = [np.zeros((4, 1, 3), np.float32)]*3
        runtime.cancel('light')
        with self.assertRaises(runtime.Cancelled), runtime.job('light'):
            deflicker._gains(links, np.zeros((3, 2), np.float32), [0, 4])

    def test_weights_keep_a_straight_line(self):
        for low, high in ((-15, 16), (0, 16), (-4, 3)):
            offsets = np.arange(low, high, dtype=float)
            w = deflicker._weights(offsets)
            self.assertAlmostEqual(float(w.sum()), 1)
            self.assertAlmostEqual(float((w*(5+.3*offsets)).sum()), 5)


if __name__ == '__main__':
    unittest.main()
