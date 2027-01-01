"""Mid-run cancellation for every 1× method and exact tiling parity for denoise_rgb."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core import runtime
from srlab.image import area
from srlab.image import deblur
from srlab.image import letters
from srlab.image import recommendations
from srlab.image import restore
from srlab.image import shadows
from srlab.server import app as server
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]


class _CancelAfterFirstCheck(runtime.Job):
    """Becomes cancelled only after the first check, so one entry step() cannot pass."""

    def __init__(self):
        super().__init__()
        self.checks = 0

    @property
    def cancelled(self) -> bool:
        self.checks += 1
        return self.checks > 1

    @cancelled.setter
    def cancelled(self, _value: bool) -> None:
        pass


@contextmanager
def stop_after_first(job_id: str):
    entry = _CancelAfterFirstCheck()
    with runtime._lock:
        runtime._jobs[job_id] = entry
    with runtime.job(job_id):
        yield entry


def _whole_denoise(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Reference whole-image Non-local Means before tiling."""
    if strength == 0 or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    smooth = cv.fastNlMeansDenoisingColored(bgr, None, 2+19*strength, 3+23*strength, 5, 15)
    smooth = cv.cvtColor(smooth, cv.COLOR_BGR2RGB)
    blend = min(1.0, 1.45*strength)
    return cv.addWeighted(rgb, 1-blend, smooth, blend, 0)


class MidRunStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples'/'nasa-astronaut.png') as im:
            cls.astro = np.array(im.convert('RGB'))  # 512x512: > 448 tile and > 288 stripe
        cls.wide = np.ascontiguousarray(np.tile(cls.astro, (2, 2, 1))[:820, :820])  # > 768 denoise tile
        enc = cv.imencode('.jpg', cv.cvtColor(cls.astro, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 25])[1]
        cls.blocky = cv.cvtColor(cv.imdecode(enc, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
        # Blurred text page so letters.measure() runs through its trial loop.
        page = np.full((480, 900, 3), (225, 224, 220), np.uint8)
        for n, line in enumerate(('Open the settings page and', 'choose a folder for backup',
                                  'finished at 14:35 today', 'two files were skipped',
                                  'check the whole list again', 'write down what failed')):
            cv.putText(page, line, (40, 80+68*n), cv.FONT_HERSHEY_DUPLEX, 1.5, (25, 25, 30), 2, cv.LINE_AA)
        light = cv.GaussianBlur((page/255.)**2.2, (0, 0), 4.0)*.95
        cls.text_blur = np.uint8(np.clip(255*np.clip(light, 0, 1)**(1/2.2), 0, 255))

    def test_methods_cancel_mid_run_after_first_check(self):
        # Each method must check step() more than once so a single check at entry cannot pass.
        cases = [
            ('denoise', self.wide),
            ('deblock', self.blocky),
            ('portrait', self.astro),
            ('landscape', self.astro),
            ('phone', self.astro),
            ('detail', self.astro),
            ('photo', self.astro),
        ]
        threads_before = cv.getNumThreads()
        for method, rgb in cases:
            with self.subTest(method=method):
                with self.assertRaises(runtime.Cancelled), stop_after_first(f'stop-{method}') as entry:
                    restore.restore_image(rgb, method, .55)
                self.assertGreaterEqual(entry.checks, 2)
        self.assertEqual(cv.getNumThreads(), threads_before)

    def test_shadows_lift_and_base_cancel_mid_run(self):
        tall = np.vstack([self.astro, self.astro[:120]])  # 632 rows > _STRIPE=512
        with self.assertRaises(runtime.Cancelled), stop_after_first('stop-lift') as entry:
            shadows.lift_rgb(tall, .55)
        self.assertGreaterEqual(entry.checks, 2)

        gray = cv.cvtColor(self.astro, cv.COLOR_RGB2GRAY)
        with self.assertRaises(runtime.Cancelled), stop_after_first('stop-base') as entry:
            shadows._base(gray)
        self.assertGreaterEqual(entry.checks, 2)

    def test_letters_measure_and_split_cancel_mid_run(self):
        gray = cv.cvtColor(self.text_blur, cv.COLOR_RGB2GRAY)
        with self.assertRaises(runtime.Cancelled), stop_after_first('stop-letters-measure') as entry:
            letters.measure(gray)
        self.assertGreaterEqual(entry.checks, 2)

        ground = letters._ground(gray, 160)
        with self.assertRaises(runtime.Cancelled), stop_after_first('stop-letters-split') as entry:
            letters._split(gray, ground, 22.0)
        self.assertGreaterEqual(entry.checks, 2)

    def test_restore_cancels_inside_denoise_before_deblur_runs(self):
        # Bypass deblock_rgb so cancellation is proved specifically inside restore's aside() denoise stage.
        with (patch.object(restore, 'deblock_rgb', side_effect=lambda rgb, _s: rgb),
              patch.object(deblur, 'deblur_rgb', side_effect=AssertionError('should stop before deblur'))):
            with self.assertRaises(runtime.Cancelled), stop_after_first('stop-restore') as entry:
                restore.restore_image(self.wide, 'restore', .55)
        self.assertGreaterEqual(entry.checks, 2)

    def test_auto_analyze_and_before_upscaling_cancel_mid_run(self):
        # Smooth scene with no grain trial so cancellation must come from recommendations.py itself.
        y, x = np.mgrid[:512, :512].astype(np.float32)
        clean = np.dstack([40+x/4, 60+y/4, 90+(x+y)/8]).astype(np.uint8)
        cv.circle(clean, (256, 256), 120, (200, 170, 120), -1, cv.LINE_AA)
        with patch.object(recommendations, 'grain_dose', side_effect=AssertionError('should stop before grain_dose')):
            with self.assertRaises(runtime.Cancelled), stop_after_first('stop-analyze') as entry:
                recommendations.analyze(clean)
            self.assertGreaterEqual(entry.checks, 2)

            with self.assertRaises(runtime.Cancelled), stop_after_first('stop-before-sr') as entry:
                recommendations.before_upscaling(clean)
            self.assertGreaterEqual(entry.checks, 2)

    def test_analyze_can_be_stopped(self):
        def fake_analyze(rgb, full=0):
            runtime.cancel('a')
            runtime.step()
            return {'method': 'tone'}

        client = app.test_client()
        with patch.object(recommendations, 'analyze', side_effect=fake_analyze):
            with (ROOT/'examples'/'nasa-astronaut.png').open('rb') as photo:
                stopped = client.post('/api/analyze', data={'image': (photo, 'nasa.png'), 'job': 'a'})
            with (ROOT/'examples'/'nasa-astronaut.png').open('rb') as photo:
                plain = client.post('/api/analyze', data={'image': (photo, 'nasa.png')})
        self.assertEqual(stopped.status_code, 409)
        self.assertEqual(plain.status_code, 200)

    def test_restore_with_area_runs_denoise_in_aside_without_rewinding_progress(self):
        # Mask stops 78 px before tile border 768 (> runtime.REACH=64), while motion=20
        # deblur reads 120 px past the mask. Without aside(), denoise_rgb would skip
        # tiles at x>=768 or y>=768 and corrupt deblur output inside the mask.
        scene = np.ascontiguousarray(np.tile(self.astro, (2, 2, 1))[:880, :880])
        rng = np.random.default_rng(9)
        scene = np.clip(scene.astype(np.int16)+rng.normal(0, 14, scene.shape), 0, 255).astype(np.uint8)
        mask = np.zeros(scene.shape[:2], np.uint8)
        mask[670:690, 670:690] = 255
        params = {'blur': 1.2, 'motion': 20., 'angle': 0.}
        whole = restore.restore_image(scene, 'restore', .55, params)
        seen_progress = []
        real_step = runtime.step

        def record_step(done=0, total=0):
            real_step(done, total)
            d, t = runtime.progress('restore-area-prog')
            if t > 0:
                seen_progress.append((d, t))

        with patch.object(runtime, 'step', record_step), runtime.job('restore-area-prog'), runtime.only(mask):
            part = restore.restore_image(scene, 'restore', .55, params)
        np.testing.assert_array_equal(area.blend_area(scene, part, mask),
                                      area.blend_area(scene, whole, mask))
        ratios = [d/t for d, t in seen_progress]
        self.assertTrue(ratios)
        self.assertEqual(ratios, sorted(ratios))


class DenoiseTilingParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT/'examples'/'nasa-astronaut.png') as im:
            astro = np.array(im.convert('RGB'))
        big = np.ascontiguousarray(np.tile(astro, (2, 2, 1))[:820, :820])
        rng = np.random.default_rng(123)
        cls.noisy = np.clip(big.astype(np.int16)+rng.normal(0, 12, big.shape), 0, 255).astype(np.uint8)

    def test_tiled_denoise_matches_whole_image_exactly(self):
        # Covers smaller than one tile, 1 px past tile border, and odd dimensions > tile.
        shapes = [
            (77, 113),    # smaller than one 768 px tile, odd sides
            (769, 769),   # 1 px past 768 px tile boundary
            (781, 793),   # odd sides spanning 2x2 tiles
        ]
        threads_before = cv.getNumThreads()
        for h, w in shapes:
            rgb = np.ascontiguousarray(self.noisy[:h, :w])
            for strength in (0.0, 0.3, 0.55, 1.0):
                with self.subTest(shape=(h, w), strength=strength):
                    want = _whole_denoise(rgb, strength)
                    got = restore.denoise_rgb(rgb, strength)
                    np.testing.assert_array_equal(got, want)
                    self.assertFalse(np.shares_memory(got, rgb))
        self.assertEqual(cv.getNumThreads(), threads_before)

    def test_denoise_and_profiles_skip_outside_tiles_and_keep_pixels(self):
        mask = np.zeros(self.noisy.shape[:2], np.uint8)
        mask[10:60, 10:60] = 255  # far from bottom-right tile (>= 768)
        for method in ('denoise', 'portrait', 'landscape', 'phone'):
            with self.subTest(method=method):
                whole = restore.restore_image(self.noisy, method, .55)
                with runtime.only(mask):
                    part = restore.restore_image(self.noisy, method, .55)
                # Bottom-right tile lies beyond REACH=64 from mask and must remain exact source pixels.
                np.testing.assert_array_equal(part[768:, 768:], self.noisy[768:, 768:])
                blended = area.blend_area(self.noisy, part, mask)
                np.testing.assert_array_equal(blended, area.blend_area(self.noisy, whole, mask))
                np.testing.assert_array_equal(blended[mask == 0], self.noisy[mask == 0])


class SameIdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buf = BytesIO()
        Image.fromarray(np.full((16, 16, 3), 120, np.uint8)).save(buf, 'PNG')
        cls.photo = buf.getvalue()

    def tearDown(self):
        with runtime._lock:
            runtime._jobs.pop('twin', None)
            runtime._jobs.pop('list', None)

    def post(self, job_id: str):
        with app.test_client().post(
            '/api/restore',
            data={'image': (BytesIO(self.photo), 'a.png'), 'method': 'photo', 'strength': '1', 'job': job_id},
        ) as reply:
            return reply.status_code

    def _run_pair(self, fake_restore):
        real_job = runtime.job
        entered, second_queued = [], Event()

        @contextmanager
        def track_job(job_id):
            with real_job(job_id):
                entered.append(job_id)
                if len(entered) == 2:
                    second_queued.set()
                yield

        return patch.object(server, 'restore_image', fake_restore), patch.object(server, 'job', track_job), second_queued

    def test_the_second_keeps_its_progress_and_stop(self):
        first_in, release_first = Event(), Event()
        second_in, release_second = Event(), Event()
        calls = 0

        def fake_restore(rgb, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                runtime.stage(2, 2)
                first_in.set()
                release_first.wait(10)
                return rgb.copy()
            runtime.step(6, 10)
            second_in.set()
            release_second.wait(10)
            runtime.step(7, 10)
            return rgb.copy()

        p_restore, p_job, second_queued = self._run_pair(fake_restore)
        results = {}
        t1 = Thread(target=lambda: results.__setitem__(1, self.post('twin')))
        t2 = Thread(target=lambda: results.__setitem__(2, self.post('twin')))
        with p_restore, p_job:
            t1.start()
            try:
                self.assertTrue(first_in.wait(10))
                t2.start()
                self.assertTrue(second_queued.wait(10))
                release_first.set()
                self.assertTrue(second_in.wait(10))
                with app.test_client().get('/api/progress/twin') as prog:
                    seen = prog.get_json()
                with app.test_client().post('/api/cancel', data={'job': 'twin'}) as stop:
                    self.assertEqual(stop.status_code, 204)
            finally:
                release_first.set()
                release_second.set()
                t1.join(10)
                if t2.ident is not None:
                    t2.join(10)
        self.assertEqual(seen, {'done': 6, 'total': 10, 'stage': 1, 'stages': 1})
        self.assertEqual((results[1], results[2]), (200, 409))
        self.assertNotIn('twin', runtime._jobs)

    def test_stop_reaches_both(self):
        first_in, release_first = Event(), Event()

        def fake_restore(rgb, *_args, **_kwargs):
            runtime.stage(2, 2)
            first_in.set()
            release_first.wait(10)
            runtime.step(1, 2)
            return rgb.copy()

        p_restore, p_job, second_queued = self._run_pair(fake_restore)
        results = {}
        t1 = Thread(target=lambda: results.__setitem__(1, self.post('twin')))
        t2 = Thread(target=lambda: results.__setitem__(2, self.post('twin')))
        with p_restore, p_job:
            t1.start()
            try:
                self.assertTrue(first_in.wait(10))
                t2.start()
                self.assertTrue(second_queued.wait(10))
                with app.test_client().post('/api/cancel', data={'job': 'twin'}) as stop:
                    self.assertEqual(stop.status_code, 204)
            finally:
                release_first.set()
                t1.join(10)
                if t2.ident is not None:
                    t2.join(10)
        self.assertEqual((results[1], results[2]), (409, 409))
        self.assertNotIn('twin', runtime._jobs)

    def test_stop_between_two_requests_stops_the_next(self):
        self.assertEqual(self.post('list'), 200)
        runtime.cancel('list')
        self.assertEqual(self.post('list'), 409)
        self.assertEqual(self.post('list'), 200)
        self.assertNotIn('list', runtime._jobs)
        self.assertNotIn('twin', runtime._jobs)


if __name__ == '__main__':
    unittest.main()
