"""Tests for 16-bit grayscale PNGs, ModelError/MemoryError handling, and shadows progress."""
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import ExifTags, Image

from srlab.core import engine
from srlab.core import runtime
from srlab.image import ffdnet
from srlab.image import jpeg_ai
from srlab.image import learned
from srlab.image import shadows
from srlab.image import superres
from srlab.server import app as server
from srlab.server.app import app
from srlab.video import video_io

ROOT = Path(__file__).resolve().parents[1]


def _png_bytes(arr: np.ndarray, **save_kw) -> bytes:
    f = BytesIO()
    Image.fromarray(arr).save(f, 'PNG', **save_kw)
    return f.getvalue()


class Png16BitTests(unittest.TestCase):
    def post(self, data: bytes, route: str = '/api/restore', **fields):
        fields = {'method': 'detail', 'strength': '0'} | fields
        return app.test_client().post(route, data={'image': (BytesIO(data), 'g16.png'), **fields})

    def test_16bit_gray_ramp_scales_by_257_and_keeps_exif_and_date(self):
        # Full 0..65535 range including rounding boundaries (128 -> 0, 129 -> 1, 65407 -> 254, 65408 -> 255).
        row = np.linspace(0, 65535, 256, dtype=np.uint16)
        row[:6] = [0, 128, 129, 257, 16384, 65407]
        row[-2:] = [65408, 65535]
        arr = np.tile(row, (40, 1))
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        exif[ExifTags.Base.DateTime] = '2025:06:07 08:09:10'
        data = _png_bytes(arr, exif=exif)

        resp = self.post(data)
        self.assertEqual(resp.status_code, 200, resp.data[:300])
        with Image.open(BytesIO(resp.data)) as im:
            self.assertEqual(im.mode, 'RGB')
            got = np.array(im)
            self.assertEqual(im.info.get('Creation Time'), '2025:06:07 08:09:10')
        want_gray = np.rint(np.rot90(arr, -1) / 257.0).astype(np.uint8)
        want = np.repeat(want_gray[..., None], 3, axis=2)
        np.testing.assert_array_equal(got, want)

    def test_16bit_gray_transparency_compares_original_16bit_values(self):
        # 25700 and 25701 both round to 100 in 8-bit; only 25700 must become transparent.
        for key in (25700, 0):
            arr = np.array([[0, 25700, 25701, 65535]] * 24, dtype=np.uint16)
            data = _png_bytes(arr, transparency=key)
            with self.subTest(transparency=key):
                resp = self.post(data)
                self.assertEqual(resp.status_code, 200, resp.data[:300])
                with Image.open(BytesIO(resp.data)) as im:
                    self.assertEqual(im.mode, 'RGBA')
                    got = np.array(im)
                want_gray = np.rint(arr / 257.0).astype(np.uint8)
                np.testing.assert_array_equal(got[..., 0], want_gray)
                np.testing.assert_array_equal(got[..., 1], want_gray)
                np.testing.assert_array_equal(got[..., 2], want_gray)
                want_alpha = np.where(arr == key, 0, 255).astype(np.uint8)
                np.testing.assert_array_equal(got[..., 3], want_alpha)

    def test_16bit_gray_with_crop_and_with_shrink(self):
        yy, xx = np.mgrid[:80, :120]
        arr = ((yy * 512 + xx * 200) % 65536).astype(np.uint16)
        data = _png_bytes(arr)

        # Crop at 1:1
        resp = self.post(data, crop='20,10,80,50')
        self.assertEqual(resp.status_code, 200, resp.data[:300])
        with Image.open(BytesIO(resp.data)) as im:
            got = np.array(im)
        want = np.repeat(np.rint(arr[10:50, 20:80] / 257.0).astype(np.uint8)[..., None], 3, axis=2)
        np.testing.assert_array_equal(got, want)

        # Shrink when above MAX_PIXELS
        flat = np.full((80, 120), 16384, dtype=np.uint16)  # 16384/257 ≈ 64
        with patch.object(server, 'MAX_PIXELS', 4000):
            resp = self.post(_png_bytes(flat), shrink='1')
            self.assertEqual(resp.status_code, 200, resp.data[:300])
            with Image.open(BytesIO(resp.data)) as im:
                got = np.array(im)
            self.assertLessEqual(got.shape[0] * got.shape[1], 4000)
            np.testing.assert_array_equal(got, 64)

            # Shrink + crop together
            resp_crop = self.post(_png_bytes(flat), shrink='1', crop='4,4,40,30')
            self.assertEqual(resp_crop.status_code, 200, resp_crop.data[:300])
            with Image.open(BytesIO(resp_crop.data)) as im:
                got_crop = np.array(im)
            self.assertEqual(got_crop.shape, (26, 36, 3))
            np.testing.assert_array_equal(got_crop, 64)

    def test_8bit_gray_and_rgb_unchanged(self):
        rng = np.random.default_rng(7)
        gray8 = rng.integers(0, 256, (32, 48), dtype=np.uint8)
        rgb8 = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
        for arr, want in ((gray8, np.repeat(gray8[..., None], 3, axis=2)), (rgb8, rgb8)):
            resp = self.post(_png_bytes(arr))
            self.assertEqual(resp.status_code, 200)
            with Image.open(BytesIO(resp.data)) as im:
                np.testing.assert_array_equal(np.array(im), want)


class ModelErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(ROOT / 'examples' / 'nasa-astronaut.png') as im:
            cls.sample = np.array(im.convert('RGB'))[:64, :64]
        cls.png = _png_bytes(cls.sample)

    def _post(self, route: str, **fields):
        return app.test_client().post(route, data={'image': (BytesIO(self.png), 'a.png'), **fields})

    def test_missing_and_bad_sha_models_return_422_json_in_vietnamese(self):
        real_read = Path.read_bytes

        def make_reader(target_name: str, kind: str):
            def fake_read(path: Path):
                if path.name == target_name:
                    if kind == 'missing':
                        raise FileNotFoundError(str(path))
                    return b'not-a-valid-onnx-model'
                return real_read(path)
            return fake_read

        cases = [
            ('ffdnet', 'ffdnet_rgb_core.onnx', '/api/restore', {'method': 'ml_denoise', 'strength': '.5'},
             'Thiếu mô hình FFDNet', 'SHA-256'),
            ('jpeg_ai', 'dncnn3_y.onnx', '/api/restore', {'method': 'jpeg_ai', 'strength': '.5'},
             'Thiếu mô hình DnCNN-3', 'SHA-256'),
            ('learned', 'realesrgan-x4v3-native.onnx', '/api/restore', {'method': 'learned', 'strength': '.5', 'denoise': '1'},
             'Thiếu mô hình AI', 'SHA-256'),
            ('superres_main', 'realesrgan-x4v3-phases.onnx', '/api/upscale', {'method': 'sr_ai', 'scale': '2', 'strength': '.5', 'denoise': '1'},
             'Thiếu mô hình phóng ảnh', 'SHA-256'),
            ('superres_mild', 'realesrgan-wdn-x4v3-phases.onnx', '/api/upscale', {'method': 'sr_ai', 'scale': '2', 'strength': '.5', 'denoise': '.5'},
             'Thiếu mô hình phóng ảnh', 'SHA-256'),
        ]
        for name, filename, route, fields, miss_txt, sha_txt in cases:
            for kind, expected in (('missing', miss_txt), ('bad_sha', sha_txt)):
                with self.subTest(model=name, kind=kind), patch.object(Path, 'read_bytes', make_reader(filename, kind)), self.assertLogs(app.logger):
                    resp = self._post(route, **fields)
                    self.assertEqual(resp.status_code, 422, resp.data[:300])
                    self.assertTrue(resp.is_json)
                    self.assertIn(expected, resp.get_json()['error'])
        self.assertTrue(hasattr(engine, 'ModelError'))
        self.assertTrue(issubclass(engine.ModelError, RuntimeError))
        with patch.object(Path, 'read_bytes', make_reader('realesrgan-x4v3-phases.onnx', 'missing')):
            with self.assertRaises(engine.ModelError) as ctx:
                superres.model_bytes()
            self.assertNotIsInstance(ctx.exception, engine.InferenceError)

    def test_memory_error_returns_422_json_in_vietnamese(self):
        with patch.object(server, 'restore_image', side_effect=MemoryError()), self.assertLogs(app.logger):
            resp = self._post('/api/restore', method='detail', strength='.5')
        self.assertEqual(resp.status_code, 422, resp.data[:300])
        self.assertTrue(resp.is_json)
        msg = resp.get_json()['error'].lower()
        self.assertIn('bộ nhớ', msg)

    def test_video_missing_and_bad_sha_model_reports_model_error_message(self):
        real_read = Path.read_bytes

        def make_reader(kind: str):
            def fake_read(path: Path):
                if path.name == 'realesrgan-x4v3-phases.onnx':
                    if kind == 'missing':
                        raise FileNotFoundError(str(path))
                    return b'bad-model'
                return real_read(path)
            return fake_read

        with TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / 'clip.mp4'
            subprocess.run(
                video_io._command('-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=96x64:r=12:d=1',
                                  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-an', clip_path),
                check=True, capture_output=True,
            )
            client = app.test_client()
            opened = client.post('/api/video/open', data={'video': (BytesIO(clip_path.read_bytes()), 'clip.mp4')})
            self.assertEqual(opened.status_code, 200)
            clip_id = opened.get_json()['id']

            for kind, expected in (('missing', 'Thiếu mô hình phóng ảnh'), ('bad_sha', 'SHA-256')):
                with self.subTest(kind=kind), patch.object(Path, 'read_bytes', make_reader(kind)):
                    jid = uuid4().hex
                    r = client.post('/api/video/run', data={
                        'id': clip_id, 'job': jid, 'scale': '2', 'length': '0.5',
                        'methods': 'vsr_frame', 'strength': '0.5',
                    })
                    self.assertEqual(r.status_code, 202, r.data[:300])
                    status = None
                    deadline = time.time() + 15
                    while time.time() < deadline:
                        status = client.get('/api/video/job/' + jid).get_json()
                        if status['state'] != 'running':
                            break
                        time.sleep(0.03)
                    self.assertEqual(status['state'], 'error')
                    self.assertIn(expected, status['error'])
                    self.assertNotIn('Xử lý video bị lỗi', status['error'])


class ShadowsProgressTests(unittest.TestCase):
    def test_shadows_progress_never_rewinds_and_lift_still_stops(self):
        # Dark grainy photo large enough for multiple FFDNet tiles and multiple lift_rgb stripes (> 512 rows).
        with Image.open(ROOT / 'examples' / 'nasa-astronaut.png') as im:
            astro = np.array(im.convert('RGB'))
        dark = np.clip(np.rint(np.tile(astro, (2, 2, 1))[:620, :620] * 0.25), 0, 255).astype(np.float32)
        z = cv.GaussianBlur(np.random.default_rng(5).normal(0, 1, dark.shape[:2]).astype(np.float32), (0, 0), 0.8)
        grainy = np.uint8(np.clip(np.rint(dark + (z * 8 / z.std())[..., None]), 0, 255))

        seen_ratios = []
        real_step = runtime.step

        def watch(done=0, total=0):
            real_step(done, total)
            d, t = runtime.progress('shadows-prog')
            if t > 0:
                seen_ratios.append(d / t)

        with patch.object(runtime, 'step', watch), patch.object(shadows, 'step', watch), runtime.job('shadows-prog'):
            shadows.shadows_rgb(grainy, 0.55)

        self.assertTrue(seen_ratios, 'Expected FFDNet denoising step to report progress')
        self.assertEqual(seen_ratios[-1], 1.0)
        self.assertEqual(seen_ratios, sorted(seen_ratios), f'Progress went backward: {seen_ratios}')


if __name__ == '__main__':
    unittest.main()
