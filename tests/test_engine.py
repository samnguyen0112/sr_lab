"""OpenVINO engine: accuracy, fallback to the CPU, tiling and privacy."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image

from srlab.core import engine
from srlab.core.engine import Network, blocks
from srlab.server.app import app

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'models/realesrgan-x4v3-phases.onnx': 3, 'models/realesrgan-x4v3-native.onnx': 3,
          'models/ffdnet_rgb_core.onnx': 13, 'models/dncnn3_y.onnx': 1}
SMALL = (ROOT/'models/ffdnet_rgb_core.onnx').read_bytes()


def sample(channels, h=70, w=90):
    return np.random.default_rng(3).random((1, channels, h, w), np.float32)


class FakeGpu:
    """Runs "GPU" work on the CPU, then breaks it from the given inference on."""

    def __init__(self, fault, after=0):
        self.real, self.fault, self.left, self.compiled = engine._core(), fault, after, []

    def read_model(self, data):
        return self.real.read_model(data)

    def compile_model(self, model, device, config=None):
        self.compiled.append(device)
        real = self.real.compile_model(model, 'CPU')
        return real if device == 'CPU' else FakeCompiled(self, real)


class FakeCompiled:
    def __init__(self, gpu, real):
        self.gpu, self.real = gpu, real

    def create_infer_request(self):
        return FakeRequest(self.gpu, self.real.create_infer_request())


class FakeRequest:
    def __init__(self, gpu, real):
        self.gpu, self.real, self.bad = gpu, real, False

    def infer(self, inputs, **options):
        self.bad = self.gpu.left <= 0
        self.gpu.left -= 1
        if self.bad and self.gpu.fault == 'error':
            raise RuntimeError('[GPU] out of memory')
        self.real.infer(inputs, **options)

    def get_output_tensor(self, index):
        tensor = self.real.get_output_tensor(index)
        if self.bad:
            tensor.data[:] = 0 if self.gpu.fault == 'zeros' else tensor.data+.2
        return tensor


class NetworkTests(unittest.TestCase):
    def setUp(self):
        engine._prepared.clear()
        self.addCleanup(engine._prepared.clear)

    @unittest.skipUnless(engine.gpu_name(), 'no Intel GPU')
    def test_gpu_matches_cpu_for_every_model(self):
        for name, channels in MODELS.items():
            data, x = (ROOT/name).read_bytes(), sample(channels)
            want = Network(data, gpu=False)(x)
            for fast, limit in ((False, 2e-4), (True, .02)):
                with self.subTest(name=name, fast=fast):
                    net = Network(data, fast=fast)
                    got = net(x)
                    self.assertTrue(net.device)
                    self.assertLess(float(np.abs(got-want).mean()), limit)

    def test_broken_gpu_is_replaced_by_the_cpu(self):
        x = sample(13)
        want = Network(SMALL, gpu=False)(x)
        # after=0: caught by the self-check; after=2: fails in the middle of a job.
        for fault, after in (('zeros', 0), ('offset', 0), ('error', 0), ('error', 2)):
            with self.subTest(fault=fault, after=after):
                engine._prepared.clear()
                fake = FakeGpu(fault, after)
                with patch.object(engine, '_core', return_value=fake), \
                        patch.object(engine, 'gpu_name', return_value='Test GPU'):
                    net = Network(SMALL)
                    results = [net(x) for _ in range(3)]
                self.assertIn('GPU', fake.compiled)
                self.assertEqual(net.device, '')
                for got in results:
                    np.testing.assert_array_equal(got, want)

    def test_errors_on_the_cpu_are_not_hidden(self):
        with self.assertRaises(engine.InferenceError):
            Network(SMALL, gpu=False)(sample(5))

    def test_page_gets_a_readable_message(self):
        f = BytesIO()
        Image.fromarray(np.uint8(sample(3)[0].transpose(1, 2, 0)*255)).save(f, 'PNG')
        with patch.object(Network, '_run', side_effect=RuntimeError('out of memory')), self.assertLogs(app.logger):
            r = app.test_client().post('/api/upscale', data={'image': (BytesIO(f.getvalue()), 'a.png'),
                                                             'scale': '2', 'method': 'sr_ai', 'strength': '1'})
        self.assertEqual(r.status_code, 422)
        self.assertIn('error', r.get_json())

    def test_prepared_models_are_reused_but_results_are_not_shared(self):
        a, b = Network(SMALL, gpu=False), Network(SMALL, gpu=False)
        first = a(sample(13))
        kept = first.copy()
        with patch.object(engine, '_core', side_effect=AssertionError):
            b(np.zeros((1, 13, 70, 90), np.float32))
        np.testing.assert_array_equal(first, kept)
        for n in range(engine._KEEP+2):
            a(sample(13, 20+n, 20))
        self.assertEqual(len(engine._prepared), engine._KEEP)


class BlockTests(unittest.TestCase):
    def test_equal_blocks_with_full_context(self):
        for h, w, core, halo in ((1, 1, 8, 2), (64, 65, 16, 4), (17, 200, 16, 4), (96, 40, 32, 10), (31, 33, 16, 12)):
            with self.subTest(h=h, w=w):
                count, shapes = np.zeros((h, w), int), set()
                grid = np.arange(h*w).reshape(h, w)
                for tile, block, inside in blocks(h, w, core, halo):
                    count[tile] += 1
                    shapes.add(grid[block].shape)
                    np.testing.assert_array_equal(grid[block][inside], grid[tile])
                    for t, b, n in zip(tile, block, (h, w)):
                        self.assertLessEqual(b.start, max(0, t.start-halo))
                        self.assertGreaterEqual(b.stop, min(n, t.stop+halo))
                self.assertTrue((count == 1).all())
                self.assertEqual(len(shapes), 1)


class PrivacyTests(unittest.TestCase):
    def test_nothing_contacts_the_network(self):
        # OpenVINO reports usage to Google Analytics by default, already on import.
        code = '''
import socket, sys
calls = []
def refuse(*args, **kwargs):
    calls.append(args)
    raise OSError('blocked by the test')
socket.getaddrinfo = socket.create_connection = socket.socket.connect = refuse
import numpy as np
from srlab.core import engine
engine.Network(open(sys.argv[1], 'rb').read())(np.zeros((1, 13, 40, 40), np.float32))
import openvino_telemetry.utils.sender as sender
sender._flush_at_exit()
print('calls', len(calls))
'''
        with TemporaryDirectory() as home:
            env = {k: v for k, v in os.environ.items() if k not in ('OPENVINO_TELEMETRY_OPTOUT', 'CI')}
            env.update(LOCALAPPDATA=home, USERPROFILE=home, HOME=home, XDG_CONFIG_HOME=home)
            run = subprocess.run([sys.executable, '-c', code, str(ROOT/'models/ffdnet_rgb_core.onnx')],
                                 cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.stdout.strip(), 'calls 0', run.stderr[-600:])


if __name__ == '__main__':
    unittest.main()
