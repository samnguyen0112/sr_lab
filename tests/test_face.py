"""CodeFormer 1× face restoration: detection, masking, lifecycle, API and real model."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core import engine
from srlab.core.runtime import Cancelled, cancel, job
from srlab.image import face
from srlab.image.recommendations import LABELS, analyze
from srlab.image.restore import METHODS, RESTORATION_METHODS, restore_image
from srlab.server.app import FIRST_STEPS, app

ROOT = Path(__file__).resolve().parents[1]


def png(rgb: np.ndarray) -> BytesIO:
    f = BytesIO()
    Image.fromarray(rgb).save(f, 'PNG')
    f.seek(0)
    return f


def load_astronaut() -> np.ndarray:
    with Image.open(ROOT / 'examples' / 'nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))


class FakeRunner:
    """Stand-in for CodeFormerModel that shifts face pixels predictably without ONNX."""

    def __init__(self, shift=(30, -20, 15), on_infer=None):
        self.shift = np.array(shift, dtype=np.int16)
        self.on_infer = on_infer
        self.calls = 0
        self.device = 'Fake GPU'

    def infer(self, face_rgb: np.ndarray, w: float = face.FIDELITY) -> np.ndarray:
        self.calls += 1
        if self.on_infer is not None:
            self.on_infer(self.calls)
        return np.clip(face_rgb.astype(np.int16) + self.shift, 0, 255).astype(np.uint8)


class FakeFaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.astro = load_astronaut()

    def post(self, rgb: np.ndarray, **fields):
        data = {'image': (png(rgb), 'a.png'), 'method': 'face', 'strength': '0.55', **fields}
        return app.test_client().post('/api/restore', data=data)

    def test_outside_mask_unchanged_and_no_cv_resize(self):
        fake = FakeRunner()
        before = self.astro.copy()
        with patch.object(face, '_runner', fake), patch.object(cv, 'resize', side_effect=AssertionError('no resize')):
            out, count, mask = face.face_restore(self.astro, 0.55, return_mask=True)
        self.assertEqual(count, 1)
        self.assertEqual(fake.calls, 1)
        self.assertTrue(mask.any())
        self.assertTrue((~mask).any())
        np.testing.assert_array_equal(self.astro, before)
        np.testing.assert_array_equal(out[~mask], self.astro[~mask])
        self.assertGreater(np.abs(out[mask].astype(int) - self.astro[mask]).mean(), 5.0)

    def test_zero_strength_returns_exact_copy_without_detector_or_model(self):
        with (patch.object(face, 'detect_faces', side_effect=AssertionError),
              patch.object(face, '_runner', side_effect=AssertionError)):
            out = restore_image(self.astro, 'face', 0.0)
        np.testing.assert_array_equal(out, self.astro)
        self.assertFalse(np.shares_memory(out, self.astro))

    def test_strength_blending_saturates_at_default_55_percent(self):
        fake = FakeRunner(shift=(40, 40, 40))
        with patch.object(face, '_runner', fake):
            half = restore_image(self.astro, 'face', 0.275)
            default = restore_image(self.astro, 'face', 0.55)
            full = restore_image(self.astro, 'face', 1.0)
        np.testing.assert_array_equal(default, full)
        d_half = np.abs(half.astype(int) - self.astro).mean()
        d_def = np.abs(default.astype(int) - self.astro).mean()
        self.assertGreater(d_half, 0.35 * d_def)
        self.assertLess(d_half, 0.65 * d_def)

    def test_no_face_returns_exact_original_without_loading_model_and_sets_header(self):
        noise = np.random.default_rng(11).integers(0, 256, (200, 240, 3), np.uint8)
        with patch.object(face, '_runner', side_effect=AssertionError('must not load model')):
            with self.post(noise) as reply:
                self.assertEqual(reply.status_code, 200)
                self.assertEqual(reply.headers.get('X-Faces-Restored'), '0')
                with Image.open(BytesIO(reply.data)) as im:
                    np.testing.assert_array_equal(np.array(im), noise)

    def test_face_too_small_is_skipped(self):
        # Astronaut face is ~90x113 in 512x512; scaling to 140x140 makes it ~25x31 (< 40 px).
        small = cv.resize(self.astro, (140, 140), interpolation=cv.INTER_AREA)
        canvas = np.full((320, 320, 3), 80, np.uint8)
        canvas[90:230, 90:230] = small
        with patch.object(face, '_runner', side_effect=AssertionError('must not load model')):
            out, count = face.face_restore(canvas, 0.55)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(out, canvas)

    def test_face_too_large_is_skipped(self):
        # Scaling 512x512 by 4x makes the face ~360x450 px -> scale into 512 frame < 0.8.
        big = cv.resize(self.astro, (2048, 2048), interpolation=cv.INTER_CUBIC)
        with patch.object(face, '_runner', side_effect=AssertionError('must not load model')):
            out, count = face.face_restore(big, 0.55)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(out, big)

    def test_grayscale_photo_stays_grayscale(self):
        g = cv.cvtColor(self.astro, cv.COLOR_RGB2GRAY)
        gray_rgb = np.stack([g, g, g], axis=-1)
        fake = FakeRunner(shift=(60, -40, 25))
        with patch.object(face, '_runner', fake):
            out, count = face.face_restore(gray_rgb, 0.55)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(out[..., 0], out[..., 1])
        np.testing.assert_array_equal(out[..., 1], out[..., 2])

    def test_multiple_faces_all_restored_and_outside_unchanged(self):
        head = self.astro[30:220, 130:320]
        scene = np.full((360, 760, 3), 50, np.uint8)
        for i, x in enumerate((20, 260, 500)):
            scene[40:230, x:x + 190] = head
        fake = FakeRunner(shift=(25, 25, 25))
        with patch.object(face, '_runner', fake):
            out, count, mask = face.face_restore(scene, 0.55, return_mask=True)
            with self.post(scene) as reply:
                self.assertEqual(reply.status_code, 200)
                self.assertEqual(reply.headers.get('X-Faces-Restored'), '3')
        self.assertEqual(count, 3)
        self.assertEqual(fake.calls, 6)
        np.testing.assert_array_equal(out[~mask], scene[~mask])

    def test_stop_during_compilation_cancels_immediately(self):
        gate = threading.Event()
        started = threading.Event()

        def slow_compile():
            started.set()
            gate.wait(5.0)
            return object(), object(), ''

        with TemporaryDirectory() as tmp:
            dummy = Path(tmp) / 'codeformer.onnx'
            dummy.write_bytes(b'fake-model')
            model = face.CodeFormerModel(model_path=dummy, idle_seconds=60.0)
            model._verified = (dummy.resolve(), dummy.stat().st_size, dummy.stat().st_mtime_ns)
            with patch.object(model, '_compile_sync', side_effect=slow_compile):
                def stopper():
                    started.wait(2.0)
                    time.sleep(0.1)
                    cancel('cf-compile-stop')

                t = threading.Thread(target=stopper)
                t.start()
                t0 = time.perf_counter()
                with job('cf-compile-stop'), self.assertRaises(Cancelled):
                    with model.use():
                        pass
                elapsed = time.perf_counter() - t0
                t.join()
                gate.set()
            self.assertLess(elapsed, 1.0)
            model.release()

    def test_stop_between_two_faces_cancels_immediately(self):
        head = self.astro[30:220, 130:320]
        scene = np.full((300, 520, 3), 50, np.uint8)
        scene[40:230, 30:220] = head
        scene[40:230, 290:480] = head
        fake = FakeRunner(on_infer=lambda n: cancel('cf-between') if n == 1 else None)
        with patch.object(face, '_runner', fake), job('cf-between'):
            with self.assertRaises(Cancelled):
                face.face_restore(scene, 0.55)
        self.assertEqual(fake.calls, 1)

    def test_idle_release_frees_model_only_when_not_busy(self):
        with TemporaryDirectory() as tmp:
            dummy = Path(tmp) / 'codeformer.onnx'
            dummy.write_bytes(b'fake-model')
            model = face.CodeFormerModel(model_path=dummy, idle_seconds=0.12)
            model._verified = (dummy.resolve(), dummy.stat().st_size, dummy.stat().st_mtime_ns)
            with patch.object(model, '_compile_sync', return_value=(object(), object(), 'Fake GPU')):
                with model.use():
                    self.assertIsNotNone(model._request)
                    time.sleep(0.22)
                    # Must NOT release while running!
                    self.assertIsNotNone(model._request)
                self.assertIsNotNone(model._request)
                time.sleep(0.28)
                self.assertIsNone(model._request)
                self.assertIsNone(model._compiled)
                self.assertEqual(model.device, '')

    def test_missing_model_and_oom_report_clear_vietnamese_errors(self):
        missing = face.CodeFormerModel(model_path=ROOT / 'models_local' / 'does-not-exist.onnx')
        with patch.object(face, '_runner', missing):
            with self.post(self.astro) as reply:
                self.assertEqual(reply.status_code, 422)
                msg = reply.get_json()['error']
                self.assertIn('codeformer.onnx', msg)
                self.assertIn('README', msg)

        with TemporaryDirectory() as tmp:
            dummy = Path(tmp) / 'codeformer.onnx'
            dummy.write_bytes(b'fake')
            oom = face.CodeFormerModel(model_path=dummy)
            oom._verified = (dummy.resolve(), dummy.stat().st_size, dummy.stat().st_mtime_ns)
            with (patch.object(face, '_runner', oom),
                  patch.object(oom, '_compile_sync', side_effect=MemoryError('out of memory'))):
                with self.post(self.astro) as reply:
                    self.assertEqual(reply.status_code, 422)
                    self.assertIn('bộ nhớ', reply.get_json()['error'].lower())

    def test_bad_sha256_is_refused_for_yunet_codeformer_and_check_image(self):
        saved_detector = face._detector
        saved_verified = face._yunet_verified
        saved_cache = dict(face._check_cache)
        try:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                bad_yunet = root / 'yunet.onnx'
                bad_yunet.write_bytes(b'not-the-real-yunet')
                face._detector = None
                face._yunet_verified = False
                with (patch.object(face, 'YUNET', bad_yunet),
                      patch.object(cv.FaceDetectorYN, 'create', side_effect=AssertionError('loaded YuNet'))):
                    with self.assertRaises(face.FaceError) as err:
                        face._get_detector()
                self.assertEqual(
                    str(err.exception),
                    'Tệp dò khuôn mặt YuNet không đúng mã SHA-256. Hãy tải lại theo models/README.md.',
                )
                self.assertIsNone(face._detector)
                self.assertFalse(face._yunet_verified)

                bad_model = root / 'codeformer.onnx'
                bad_model.write_bytes(b'not-the-real-codeformer')
                model = face.CodeFormerModel(model_path=bad_model)
                with patch.object(engine, '_core', side_effect=AssertionError('loaded CodeFormer')):
                    with self.assertRaises(face.FaceError) as err:
                        with model.use():
                            pass
                self.assertEqual(
                    str(err.exception),
                    'Tệp models_local/codeformer.onnx không đúng mã SHA-256. '
                    'Hãy xuất lại theo hướng dẫn trong models/README.md.',
                )

                bad_check = root / 'codeformer_check.png'
                Image.new('RGB', (1024, 512), (12, 34, 56)).save(bad_check, 'PNG')
                face._check_cache.clear()
                with (patch.object(face, 'CHECK_IMAGE', bad_check),
                      patch.object(face.Image, 'open', side_effect=AssertionError('opened check image'))):
                    with self.assertRaises(face.FaceError) as err:
                        face._load_check_pair(bad_check)
                self.assertEqual(
                    str(err.exception),
                    'Tệp models/codeformer_check.png không đúng mã SHA-256.',
                )
        finally:
            face._detector = saved_detector
            face._yunet_verified = saved_verified
            face._check_cache.clear()
            face._check_cache.update(saved_cache)

    def test_gpu_mismatch_falls_back_to_cpu_without_parallel_cpu_check(self):
        class FakeTensor:
            def __init__(self, arr):
                self.data = arr

        class FakeReq:
            def __init__(self, device):
                self.device = device
                self.out = None

            def infer(self, inputs):
                self.out = np.ones((1, 3, 512, 512), np.float32) if self.device == 'GPU' else np.zeros((1, 3, 512, 512), np.float32)

            def get_output_tensor(self, _index):
                return FakeTensor(self.out)

        class FakeCompiled:
            def __init__(self, device):
                self.device = device

            def create_infer_request(self):
                return FakeReq(self.device)

        class FakeCore:
            def __init__(self):
                self.compiled = []

            def read_model(self, _path):
                return object()

            def compile_model(self, _model, device, config=None):
                self.compiled.append((device, (config or {}).get('INFERENCE_PRECISION_HINT')))
                return FakeCompiled(device)

        fake_core = FakeCore()
        with TemporaryDirectory() as tmp:
            dummy = Path(tmp) / 'codeformer.onnx'
            dummy.write_bytes(b'fake')
            model = face.CodeFormerModel(model_path=dummy)
            model._verified = (dummy.resolve(), dummy.stat().st_size, dummy.stat().st_mtime_ns)
            with (patch.object(engine, '_core', return_value=fake_core),
                  patch.object(engine, 'gpu_name', return_value='Test Arc GPU')):
                compiled, req, dev = model._compile_sync()
        self.assertEqual(dev, '')
        self.assertEqual(fake_core.compiled, [('GPU', 'f32'), ('CPU', 'f32')])

    def test_auto_never_picks_face_and_wiring_rules(self):
        self.assertIn('face', METHODS)
        self.assertNotIn('face', RESTORATION_METHODS)
        self.assertNotIn('face', FIRST_STEPS)
        self.assertEqual(LABELS['face'], 'Khuôn mặt AI')

        blur = cv.GaussianBlur(self.astro, (0, 0), 2.0)
        zoom = cv.resize(cv.resize(self.astro, (170, 170), interpolation=cv.INTER_AREA), (512, 512), interpolation=cv.INTER_CUBIC)
        for sample in (self.astro, blur, zoom):
            self.assertNotEqual(analyze(sample)['method'], 'face')

        client = app.test_client()
        with client.post('/api/benchmark', data={'image': (png(self.astro), 'a.png'), 'methods': 'face'}) as r:
            self.assertEqual(r.status_code, 400)
        with client.post('/api/upscale', data={'image': (png(self.astro), 'a.png'), 'scale': '2', 'first': 'face'}) as r:
            self.assertEqual(r.status_code, 400)

        with client.get('/main.js') as r:
            script = r.get_data(as_text=True)
        self.assertIn(' face:["Khuôn mặt AI"', script)
        self.assertIn('Không thấy khuôn mặt phù hợp, ảnh được giữ nguyên', script)
        self.assertIn('X-Faces-Restored', script)
        presets_line = next(s for s in script.splitlines() if s.startswith('const presets='))
        excl_line = next(s for s in script.splitlines() if s.startswith('const excludeBenchmark='))
        self.assertNotIn('"face"', presets_line)
        self.assertIn('"face"', excl_line)


class RealFaceTests(unittest.TestCase):
    @unittest.skipUnless(face.MODEL.is_file(), 'models_local/codeformer.onnx is not installed')
    def test_real_codeformer_restores_blurred_astronaut_and_keeps_outside_pixels(self):
        astro = load_astronaut()
        blurred = cv.GaussianBlur(astro, (0, 0), 1.8)
        out, count, mask = face.face_restore(blurred, 0.55, return_mask=True)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(out[~mask], blurred[~mask])
        self.assertGreater(np.abs(out[mask].astype(int) - blurred[mask]).mean(), 2.0)
        if engine.gpu_name():
            self.assertTrue(face._runner.device)
        face._runner.release()


if __name__ == '__main__':
    unittest.main()
