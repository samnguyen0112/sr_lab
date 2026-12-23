"""Video super resolution at ×2 / ×4.

vsr_fusion is the multi-frame method: every frame goes through Real-ESRGAN,
then the two frames before and after are aligned by optical flow and averaged
in. A pixel that does not match after alignment gets no weight, so moving
edges and scene cuts do not leave ghosts. vsr_frame stops before the fusion
and vsr_bicubic only interpolates; both are there to compare against.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

import cv2 as cv
import numpy as np

from superres import _arrange, interpolate, model_bytes

VIDEO_METHODS = ('vsr_fusion', 'vsr_frame', 'vsr_bicubic')
RADIUS = 2        # frames used on each side
MISMATCH = 12.    # grey levels; differences well above this are not averaged
_PAD = 8          # reflected border, hides the network's zero padding
_MIN_SIDE = 32    # optical flow needs a few pyramid levels


# --- Network -----------------------------------------------------------------

def _fields(data: bytes) -> Iterator[tuple[int, bytes | None, bytes]]:
    """Split a protobuf message into (field number, payload, raw bytes)."""
    i = 0

    def varint() -> int:
        nonlocal i
        value = shift = 0
        while True:
            byte = data[i]
            i += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while i < len(data):
        begin, key = i, varint()
        if key & 7 == 2:
            size = varint()
            i += size
            yield key >> 3, data[i-size:i], data[begin:i]
        else:
            if key & 7 == 0:
                varint()
            else:
                i += 8 if key & 7 == 1 else 4
            yield key >> 3, None, data[begin:i]


def _field(number: int, payload: bytes) -> bytes:
    out = bytearray()
    for value in (number << 3 | 2, len(payload)):
        while value > 127:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)
    return bytes(out) + payload


def fusable_model(onnx: bytes) -> bytes:
    """Rename the PRelu layers so OpenCV can run them on the GPU.

    OpenCV 4 merges an activation into the convolution before it only if the
    layer is called ChannelsPReLU, but its ONNX reader names it PReLU. Left as
    is, all 33 activations run on the CPU and each one copies the whole tensor
    back and forth. Both names are the same class, so the output is unchanged.
    """
    def node(data):
        return b''.join(_field(4, b'ChannelsPReLU') if number == 4 and payload == b'PRelu' else raw
                        for number, payload, raw in _fields(data))

    def graph(data):
        return b''.join(_field(1, node(payload)) if number == 1 else raw for number, payload, raw in _fields(data))

    return b''.join(_field(7, graph(payload)) if number == 7 else raw for number, payload, raw in _fields(onnx))


def gpu_name() -> str:
    """Name of the OpenCL GPU, or '' when frames have to run on the CPU."""
    if not cv.ocl.haveOpenCL():
        return ''
    device = cv.ocl.Device_getDefault()
    return device.name() if device.type() == cv.ocl.Device_TYPE_GPU else ''


class FrameNet:
    """Real-ESRGAN for equal-sized frames, on the GPU when it proves correct."""

    def __init__(self, gpu: bool = True):
        self.device = gpu_name() if gpu else ''
        self._model = np.frombuffer(fusable_model(model_bytes()), np.uint8)
        self._net = self._load(bool(self.device))
        self._checked = not self.device

    def _load(self, gpu: bool):
        net = cv.dnn.readNetFromONNX(self._model)
        net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv.dnn.DNN_TARGET_OPENCL if gpu else cv.dnn.DNN_TARGET_CPU)
        return net

    @staticmethod
    def _forward(net, rgb):
        net.setInput(cv.dnn.blobFromImage(rgb, 1/255., swapRB=False))
        return net.forward()[0]

    def _phases(self, rgb: np.ndarray) -> np.ndarray:
        if self._checked:
            return self._forward(self._net, rgb)
        # A faulty driver can return garbage without an error, so the first
        # frame is compared with the CPU on a patch from its middle.
        self._checked = True
        try:
            out = self._forward(self._net, rgb)
            h, w = rgb.shape[:2]
            ph, pw = min(h, 132), min(w, 132)
            y, x = (h-ph)//2, (w-pw)//2
            want = self._forward(self._load(False), rgb[y:y+ph, x:x+pw])
            edge = 0 if (ph, pw) == (h, w) else 34
            inner = np.s_[:, edge:ph-edge or None, edge:pw-edge or None]
            if np.abs(out[:, y:y+ph, x:x+pw][inner]-want[inner]).max() < .01:
                return out
        except cv.error:
            pass
        self.device = ''
        self._net = self._load(False)
        return self._forward(self._net, rgb)

    def upscale(self, rgb: np.ndarray, scale: int, strength: float) -> np.ndarray:
        """bicubic + strength × (AI − bicubic), as in the photo mode."""
        soft = interpolate(rgb, scale)
        if not strength:
            return soft
        p = _PAD if min(rgb.shape[:2]) > _PAD else 0
        phases = self._phases(cv.copyMakeBorder(rgb, p, p, p, p, cv.BORDER_REFLECT_101))
        h, w = rgb.shape[:2]
        sharp = _arrange(phases[:, p:p+h, p:p+w], scale)
        base = cv.resize(rgb, (w*scale, h*scale), interpolation=cv.INTER_NEAREST)
        sharp = np.clip(cv.scaleAdd(sharp.astype(np.float32), 255., base.astype(np.float32)), 0, 255)
        return cv.convertScaleAbs(cv.addWeighted(sharp, strength, soft.astype(np.float32), 1-strength, 0))


# --- Temporal fusion ---------------------------------------------------------

class _Aligner:
    def __init__(self, height: int, width: int, scale: int):
        self.scale = scale
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.low, self.high = (np.dstack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
                               for h, w in ((height, width), (height*scale, width*scale)))

    def __call__(self, now, other):
        """Move `other` onto `now`; return it with a 0–1 trust value per pixel."""
        flow = self.flow.calc(now['gray'], other['gray'], None)
        moved = cv.remap(other['low'], self.low+flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        miss = cv.absdiff(moved, now['low']).astype(np.float32).mean(axis=2)
        miss = cv.GaussianBlur(miss, (0, 0), 1.5)
        trust = np.exp(-(miss/MISMATCH)**2)
        # Outside the other frame there is nothing to compare with.
        x, y = cv.split(self.low+flow)
        h, w = trust.shape
        trust[(x < 0) | (y < 0) | (x > w-1) | (y > h-1)] = 0
        size = (w*self.scale, h*self.scale)
        flow = cv.resize(flow, size, interpolation=cv.INTER_LINEAR)
        route = cv.scaleAdd(flow, self.scale, self.high)
        high = cv.remap(other['high'], route, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        return high, cv.resize(trust, size, interpolation=cv.INTER_LINEAR)


def fuse(pairs: Iterable[tuple[np.ndarray, np.ndarray]], scale: int) -> Iterator[np.ndarray]:
    """Turn (input frame, upscaled frame) pairs into steadier upscaled frames.

    Holds RADIUS frames back, so a long clip never has to fit in memory.
    """
    window: deque = deque()
    now = ahead = 0  # position of the frame to finish, frames read
    align = None

    def finish(i: int) -> np.ndarray:
        current = window[i]
        total = current['high'].astype(np.float32)
        weight = np.ones(total.shape[:2], np.float32)
        for j, other in enumerate(window):
            if j != i and abs(j-i) <= RADIUS:
                moved, trust = align(current, other)
                total = cv.blendLinear(total, moved.astype(np.float32), weight, trust)
                weight += trust
        return cv.convertScaleAbs(total)

    for low, high in pairs:
        if min(low.shape[:2]) < _MIN_SIDE:
            yield high
            continue
        align = align or _Aligner(*low.shape[:2], scale)
        window.append({'low': low, 'high': high, 'gray': cv.cvtColor(low, cv.COLOR_RGB2GRAY)})
        ahead += 1
        if ahead-now > RADIUS:
            yield finish(len(window)-1-RADIUS)
            now += 1
            if len(window) > 2*RADIUS:
                window.popleft()
    while now < ahead:
        yield finish(len(window)-(ahead-now))
        now += 1


def upscale_clip(frames: Iterable[np.ndarray], scale: int, methods: Iterable[str], strength: float,
                 net: FrameNet | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (method, frame), each method in frame order.

    The AI methods share one network pass, so comparing them costs little more
    than running one.
    """
    methods = tuple(dict.fromkeys(methods))
    if not methods or any(m not in VIDEO_METHODS for m in methods):
        raise ValueError('Phương pháp phóng video không hợp lệ.')
    ready: deque = deque()

    def upscaled():
        nonlocal net
        for low in frames:
            if 'vsr_bicubic' in methods:
                ready.append(('vsr_bicubic', interpolate(low, scale)))
            if methods != ('vsr_bicubic',):
                net = net or FrameNet()
                high = net.upscale(low, scale, strength)
                if 'vsr_frame' in methods:
                    ready.append(('vsr_frame', high))
                yield low, high
            else:
                yield low, ready[-1][1]

    source = upscaled()
    for item in fuse(source, scale) if 'vsr_fusion' in methods else source:
        while ready:
            yield ready.popleft()
        if 'vsr_fusion' in methods:
            yield 'vsr_fusion', item
    while ready:
        yield ready.popleft()
