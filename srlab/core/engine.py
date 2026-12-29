"""Runs the ONNX models with OpenVINO, on the Intel GPU when it proves correct.

OpenVINO is fast with fixed input sizes, but preparing a model for the GPU
takes about a second per size. Photos are therefore cut into equal blocks, and
prepared models are kept for the next run.
"""
from __future__ import annotations

import os
import re
from collections import OrderedDict
from collections.abc import Iterator
from functools import lru_cache
from hashlib import sha256
from threading import Lock

import numpy as np

from srlab.core.runtime import tiles

# Below this many pixels the light models finish on the CPU before the GPU is ready.
GPU_PIXELS = 1_000_000
_KEEP = 8      # prepared models
_PATCH = 132   # side of the area compared with the CPU
_EDGE = 34     # widest receptive field: cutting the patch changes this much of its border
_lock = Lock()
_prepared: OrderedDict = OrderedDict()


class InferenceError(RuntimeError):
    """A model could not run on the CPU either, for example out of memory."""


class ModelError(RuntimeError):
    """A shipped model file is missing or does not match its SHA-256."""


@lru_cache(maxsize=1)
def _core():
    # Without this, importing OpenVINO contacts Google Analytics.
    os.environ['OPENVINO_TELEMETRY_OPTOUT'] = '1'
    import openvino
    return openvino.Core()


@lru_cache(maxsize=1)
def gpu_name() -> str:
    """Name of the Intel GPU, or '' when models have to run on the CPU."""
    try:
        name = _core().get_property('GPU', 'FULL_DEVICE_NAME')
    except RuntimeError:
        return ''
    return ' '.join(re.sub(r'\((R|TM|[id]GPU)\)', ' ', name).split())


def as_input(rgb: np.ndarray) -> np.ndarray:
    """uint8 (h, w, 3) → float32 (1, 3, h, w) in 0–1."""
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)*np.float32(1/255)


def _mix(model, other, share: float) -> None:
    """Turn the weights of `model` into share × its own + (1 − share) × those of `other`.

    Both must be the same network with different training. This is deep network
    interpolation (Wang et al., CVPR 2019).
    """
    from openvino import Type, opset13
    pairs = [[op for op in m.get_ordered_ops() if op.get_type_name() == 'Constant'] for m in (model, other)]
    for mine, theirs in zip(*pairs, strict=True):
        if mine.get_element_type() == Type.f32:
            mixed = np.float32(share)*mine.data+np.float32(1-share)*theirs.data
            mine.output(0).replace(opset13.constant(mixed, Type.f32).output(0))


def _infer(request, x: np.ndarray) -> np.ndarray:
    request.infer([x], share_inputs=True)
    return request.get_output_tensor(0).data.copy()


class Network:
    """One ONNX model; call it with an NCHW float32 array of any size.

    `fast` computes in 16 bits on the GPU: twice the speed for an average error
    of about 0.3 grey levels. With `other`, a second training of the same network,
    the weights are mixed: `share` of `model`, the rest of `other`.
    Use one instance per job, never across threads.
    """

    def __init__(self, model: bytes, gpu: bool = True, fast: bool = False,
                 other: bytes | None = None, share: float = 1.):
        self._model, self._other, self._share, self._fast = model, other, share, fast
        self._id = sha256(model).digest(), other and sha256(other).digest(), other and share
        self.device = gpu_name() if gpu else ''
        self._shape = self._request = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        try:
            return self._run(np.ascontiguousarray(x, np.float32))
        except RuntimeError as error:
            raise InferenceError('Không chạy được mô hình AI.') from error

    def _run(self, x: np.ndarray) -> np.ndarray:
        if x.shape != self._shape:
            self._request, self._shape = self._prepare(x.shape), x.shape
        try:
            return _infer(self._request, x)
        except RuntimeError:
            if not self.device:
                raise
        self.device = ''  # for example out of graphics memory
        self._request = self._prepare(x.shape)
        return _infer(self._request, x)

    def _prepare(self, shape: tuple[int, ...]):
        if self.device:
            try:
                compiled = self._compiled(shape, 'GPU')
                if compiled is not None:
                    return compiled.create_infer_request()
            except RuntimeError:
                pass
            self.device = ''
        return self._compiled(shape, 'CPU').create_infer_request()

    def _read(self, shape):
        core = _core()
        model = core.read_model(self._model)
        if self._other is not None:
            _mix(model, core.read_model(self._other), self._share)
        model.reshape(list(shape))
        return model

    def _compiled(self, shape, device):
        """The model prepared for one input size; None if the GPU gets it wrong."""
        half = self._fast and device == 'GPU'
        key = self._id, shape, device, half
        with _lock:
            if key not in _prepared:
                compiled = _core().compile_model(self._read(shape), device, {
                    'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f16' if half else 'f32'})
                if device == 'GPU' and not self._agrees(compiled, shape):
                    compiled = None
                _prepared[key] = compiled
                while len(_prepared) > _KEEP:
                    _prepared.popitem(last=False)
            _prepared.move_to_end(key)
            return _prepared[key]

    def _agrees(self, compiled, shape) -> bool:
        """A faulty driver can return garbage without an error: compare with the CPU."""
        x = np.random.default_rng(0).random(shape, np.float32)
        got = _infer(compiled.create_infer_request(), x)
        area, inner = [np.s_[:], np.s_[:]], [np.s_[:], np.s_[:]]
        for n in shape[2:]:
            size = min(n, _PATCH)
            start, edge = (n-size)//2, _EDGE if n > size else 0
            area.append(np.s_[start:start+size])
            inner.append(np.s_[edge:size-edge])
        patch = np.ascontiguousarray(x[tuple(area)])
        want = _infer(_core().compile_model(self._read(patch.shape), 'CPU').create_infer_request(), patch)[tuple(inner)]
        error = got[tuple(area)][tuple(inner)]-want
        return float(np.sqrt(np.mean(error**2))) < .05*float(np.sqrt(np.mean(want**2)))


def blocks(h: int, w: int, core: int, halo: int) -> Iterator[tuple]:
    """Yield (tile, block, tile inside block) as index pairs for arrays of h × w.

    Every block has the same size. It reaches at least `halo` pixels past its
    tile, or ends at the image border, so the result equals a whole-image run.
    """
    size = [min(n, core+2*halo) for n in (h, w)]
    for corner in tiles(h, w, core):
        tile, block, inside = [], [], []
        for start, n, length in zip(corner, (h, w), size):
            end = min(n, start+core)
            first = min(max(start-halo, 0), n-length)
            tile.append(np.s_[start:end])
            block.append(np.s_[first:first+length])
            inside.append(np.s_[start-first:end-first])
        yield tuple(tile), tuple(block), tuple(inside)
