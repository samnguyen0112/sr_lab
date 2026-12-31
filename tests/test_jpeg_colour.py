"""Tests for chroma deblocking in AI JPEG restoration (srlab/image/jpeg_ai.py)."""
from io import BytesIO
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _luma
from srlab.core import runtime
from srlab.image import jpeg_ai
from srlab.image.area import blend_area
from srlab.image.superres import upscale_rgb
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]


def jpeg(rgb: np.ndarray, quality: int, subsampling: int) -> np.ndarray:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='JPEG', quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.array(im.convert('RGB'))


def chroma_psnr(ref: np.ndarray, out: np.ndarray) -> float:
    r = cv.cvtColor(ref.astype(np.float32) * np.float32(1 / 255), cv.COLOR_RGB2YCrCb)
    o = cv.cvtColor(out.astype(np.float32) * np.float32(1 / 255), cv.COLOR_RGB2YCrCb)
    scores = []
    for c in (1, 2):
        mse = float(np.mean(np.square(o[:, :, c].astype(np.float64) - r[:, :, c].astype(np.float64))))
        scores.append(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    return 0.5 * sum(scores)


def luma_psnr(ref: np.ndarray, out: np.ndarray) -> float:
    mse = float(np.mean(np.square(_luma(out) - _luma(ref))))
    return 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-12))


def without_colour(rgb: np.ndarray, strength: float) -> np.ndarray:
    with patch.object(jpeg_ai, '_calm_colour', lambda *args: None):
        return jpeg_ai.deblock_ai_rgb(rgb, strength)


def isoluminant_scene(size: int = 256) -> np.ndarray:
    """Two saturated colours sharing BT.601 luma Y ≈ 128 across crisp stripes and blocks."""
    c1, c2 = (235, 92, 33), (32, 160, 215)
    c3, c4 = (203, 83, 163), (71, 164, 92)
    img = np.zeros((size, size, 3), np.uint8)
    half = size // 2
    img[:half, :half] = c1
    for x0, bw in ((8, 24), (44, 16), (72, 10), (92, 6), (108, 12)):
        img[8:half - 8, x0:x0 + bw] = c2
    yy, xx = np.mgrid[:half, :half]
    chk = (((yy // 16) + (xx // 16)) % 2) == 0
    img[:half, half:] = np.where(chk[..., None], np.array(c3, np.uint8), np.array(c4, np.uint8))
    diag = (((yy + xx) // 16) % 2) == 0
    img[half:, :half] = np.where(diag[..., None], np.array(c1, np.uint8), np.array(c2, np.uint8))
    img[half:, half:] = c3
    cv.circle(img[half:, half:], (half // 2, half // 2), half // 3, c4, -1)
    return img


def soft_disc(h: int, w: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return np.clip(255 * (1.3 - np.hypot(yy - cy, xx - cx) / r), 0, 255).astype(np.uint8)


class JpegColourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT / 'examples' / 'nasa-astronaut.png') as im:
            cls.src = np.array(im.convert('RGB'))
        cls.jpg15 = jpeg(cls.src, 15, 2)

    def test_colour_blocks_fade(self):
        # Measured chroma PSNR gain on nasa-astronaut Q15 4:2:0: +0.84 dB (35.00 -> 35.84 dB);
        # threshold is half the measured gain.
        got = jpeg_ai.deblock_ai_rgb(self.jpg15, .8)
        plain = without_colour(self.jpg15, .8)
        self.assertGreater(chroma_psnr(self.src, got), chroma_psnr(self.src, plain) + .42)

    def test_two_colours_of_equal_light_do_not_run(self):
        ref = isoluminant_scene()
        jpg = jpeg(ref, 30, 0)
        plain = chroma_psnr(ref, without_colour(jpg, .8))
        got = chroma_psnr(ref, jpeg_ai.deblock_ai_rgb(jpg, .8))
        self.assertGreaterEqual(got, plain - .3)
        # Disabling the gate (w = 1) must fail the same bound.
        with patch.object(jpeg_ai, '_UNEXPLAINED', float('inf')):
            ungated = chroma_psnr(ref, jpeg_ai.deblock_ai_rgb(jpg, .8))
        self.assertLess(ungated, plain - .3)

    def test_light_is_left_alone(self):
        got = jpeg_ai.deblock_ai_rgb(self.jpg15, .8)
        plain = without_colour(self.jpg15, .8)
        self.assertLessEqual(abs(luma_psnr(self.src, got) - luma_psnr(self.src, plain)), .05)

    def test_grey_stays_grey(self):
        gray = cv.cvtColor(self.src[:160, :180], cv.COLOR_RGB2GRAY)
        rgb = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
        for sample in (rgb, jpeg(rgb, 15, 2)):
            out = jpeg_ai.deblock_ai_rgb(sample, .8)
            np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1])
            np.testing.assert_array_equal(out[:, :, 0], out[:, :, 2])

    def test_change_is_limited(self):
        ycc = cv.cvtColor(self.jpg15, cv.COLOR_RGB2YCrCb)
        before = ycc.copy()
        clean = ycc[:, :, 0].astype(np.float32)
        jpeg_ai._calm_colour(ycc, clean, 1.0)
        np.testing.assert_array_equal(ycc[:, :, 0], before[:, :, 0])
        for c in (1, 2):
            delta = np.abs(ycc[:, :, c].astype(int) - before[:, :, c].astype(int))
            self.assertLessEqual(int(delta.max()), jpeg_ai._MOST)
            self.assertGreater(int(delta.max()), 0)

    def test_colour_follows_the_strength(self):
        ycc = cv.cvtColor(self.jpg15, cv.COLOR_RGB2YCrCb)
        before = ycc.copy()
        clean = ycc[:, :, 0].astype(np.float32)
        jpeg_ai._calm_colour(ycc, clean, .2)
        limit = .2 * jpeg_ai._MOST + 1
        for c in (1, 2):
            delta = np.abs(ycc[:, :, c].astype(int) - before[:, :, c].astype(int))
            self.assertLessEqual(int(delta.max()), limit)
            self.assertGreater(int(delta.max()), 0)

    def test_strips_leave_no_seam(self):
        part = self.jpg15[:210, :230]
        striped = jpeg_ai.deblock_ai_rgb(part, .8)
        with patch.object(jpeg_ai, '_ROWS', 1000):
            whole = jpeg_ai.deblock_ai_rgb(part, .8)
        np.testing.assert_array_equal(striped, whole)
        with patch.object(jpeg_ai, '_THREADS', 1), patch.object(jpeg_ai, '_ROWS', 16):
            serial = jpeg_ai.deblock_ai_rgb(part, .8)
        np.testing.assert_array_equal(serial, whole)

    def test_strength_zero_and_tiny_photos(self):
        np.testing.assert_array_equal(jpeg_ai.deblock_ai_rgb(self.jpg15, 0.0), self.jpg15)
        for shape in ((2, 2, 3), (3, 5, 3)):
            tiny = self.src[:shape[0], :shape[1]].copy()
            out = jpeg_ai.deblock_ai_rgb(tiny, .8)
            self.assertEqual((out.shape, out.dtype), (shape, np.uint8))

    def test_a_marked_area_equals_the_whole_photo(self):
        # Crosses the 320 px tile border and the 64-row colour strip boundary.
        mask = soft_disc(self.jpg15.shape[0], self.jpg15.shape[1], 320, 320, 55)
        whole = jpeg_ai.deblock_ai_rgb(self.jpg15, .8)
        with runtime.only(mask):
            part = jpeg_ai.deblock_ai_rgb(self.jpg15, .8)
        got = blend_area(self.jpg15, part, mask)
        np.testing.assert_array_equal(got, blend_area(self.jpg15, whole, mask))
        np.testing.assert_array_equal(got[mask == 0], self.jpg15[mask == 0])
        np.testing.assert_array_equal(got[mask == 255], whole[mask == 255])

    def test_stop_during_the_colour_step(self):
        real_blocks = jpeg_ai.blocks

        def cancel_after_tiles(*args):
            yield from real_blocks(*args)
            runtime.cancel('jpeg-colour')

        with patch.object(jpeg_ai, 'blocks', cancel_after_tiles), runtime.job('jpeg-colour'):
            with self.assertRaises(runtime.Cancelled):
                jpeg_ai.deblock_ai_rgb(self.jpg15[:180, :180], .8)

    def test_first_step_before_upscaling(self):
        small_ref = cv.resize(self.src, (256, 256), interpolation=cv.INTER_AREA)
        small_jpg = jpeg(small_ref, 15, 2)
        buf = BytesIO()
        Image.fromarray(small_jpg).save(buf, format='PNG')
        reply = app.test_client().post('/api/upscale', data={
            'image': (BytesIO(buf.getvalue()), 'a.png'),
            'scale': '2', 'method': 'sr_bicubic', 'first': 'jpeg_ai', 'first_strength': '.8',
        })
        self.assertEqual(reply.status_code, 200, reply.data[:200])
        self.assertEqual(reply.headers.get('X-Applied-First'), 'jpeg_ai')
        with Image.open(BytesIO(reply.data)) as im:
            got = np.array(im.convert('RGB'))
        expected = upscale_rgb(jpeg_ai.deblock_ai_rgb(small_jpg, .8), 2, 'sr_bicubic')
        np.testing.assert_array_equal(got, expected)


if __name__ == '__main__':
    unittest.main()
