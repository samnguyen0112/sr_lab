"""Video super resolution at ×2 / ×4.

vsr_fusion is the multi-frame method: every frame goes through Real-ESRGAN,
then the two frames before and after are aligned by optical flow and averaged
in. A pixel that does not match after alignment gets no weight, so moving
edges and scene cuts do not leave ghosts. Where the picture moves fast the match
has to be closer, or faint lines and shades would be averaged away. vsr_frame stops before the fusion
and vsr_bicubic only interpolates; both are there to compare against.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import math

import cv2 as cv
import numpy as np

from srlab.core.engine import Network, as_input
from srlab.image.superres import blend, interpolate, model_bytes

VIDEO_METHODS = ('vsr_fusion', 'vsr_frame', 'vsr_bicubic')
RADIUS = 2        # frames used on each side
MISMATCH = 12.    # grey levels; differences well above this are not averaged
SHADE = 3.        # the same for a lasting difference in light or colour, where the picture moves
FAST = 8.         # input pixels per step from which SHADE counts in full
_PAD = 8          # reflected border, hides the network's zero padding
_HALO = 34        # 34 adjacent 3×3 convolutions: receptive field across each cut
_PART = 640       # longest strip core before cutting along the longer side
_MIN_SIDE = 32    # optical flow needs a few pyramid levels
_MEAN = np.full((1, 3), 1/3, np.float32)  # of the three colours


# --- Network -----------------------------------------------------------------

class FrameNet:
    """Real-ESRGAN for equal-sized frames."""

    def __init__(self, gpu: bool = True):
        self._net = Network(model_bytes(), gpu, fast=True)

    @property
    def device(self) -> str:
        """GPU name, or '' on the CPU."""
        return self._net.device

    def upscale(self, rgb: np.ndarray, scale: int, strength: float) -> np.ndarray:
        """bicubic + strength × (AI − bicubic), as in the photo mode."""
        soft = interpolate(rgb, scale)
        if not strength:
            return soft
        h, w = rgb.shape[:2]
        padded = cv.copyMakeBorder(rgb, _PAD, _PAD, _PAD, _PAD, cv.BORDER_REFLECT_101)
        tall = h > w
        side = h if tall else w
        parts = math.ceil(side / _PART)
        if parts == 1:
            phases = self._net(as_input(padded))[0]
            return blend(rgb, phases[:, _PAD:_PAD+h, _PAD:_PAD+w], scale, strength, soft)
        core = (math.ceil(side / parts) + 7) // 8 * 8
        length = min(core + 2*_HALO, side + 2*_PAD)
        for start in range(0, side, core):
            end = min(side, start + core)
            first = min(max(start + _PAD - _HALO, 0), side + 2*_PAD - length)
            offset = start + _PAD - first
            span = end - start
            if tall:
                phases = self._net(as_input(padded[first:first+length]))[0]
                soft[start*scale:end*scale] = blend(
                    rgb[start:end], phases[:, offset:offset+span, _PAD:_PAD+w],
                    scale, strength, soft[start*scale:end*scale])
            else:
                phases = self._net(as_input(padded[:, first:first+length]))[0]
                soft[:, start*scale:end*scale] = blend(
                    rgb[:, start:end], phases[:, _PAD:_PAD+h, offset:offset+span],
                    scale, strength, soft[:, start*scale:end*scale])
            del phases
        return soft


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
        miss = cv.transform(cv.absdiff(moved, now['low']).astype(np.float32), _MEAN)
        miss = cv.GaussianBlur(miss, (0, 0), 1.5)
        trust = np.exp(-(miss/MISMATCH)**2-self._shade(moved, now['low'], flow))
        # Outside the other frame there is nothing to compare with.
        x, y = cv.split(self.low+flow)
        h, w = trust.shape
        trust[(x < 0) | (y < 0) | (x > w-1) | (y > h-1)] = 0
        size = (w*self.scale, h*self.scale)
        flow = cv.resize(flow, size, interpolation=cv.INTER_LINEAR)
        route = cv.scaleAdd(flow, self.scale, self.high)
        high = cv.remap(other['high'], route, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        return high, cv.resize(trust, size, interpolation=cv.INTER_LINEAR)

    @staticmethod
    def _shade(moved, low, flow):
        """Extra mismatch where the picture moves fast, sensitive to faint lines and shades.

        Slow parts are left alone: alignment is reliable there, and shimmering easy to see.
        """
        h, w = low.shape[:2]
        half = (w//2, h//2)  # enough for something blurred, and four times faster
        # Blurring the signed difference cancels noise, but not a line that is missing.
        change = cv.resize(cv.subtract(moved, low, dtype=cv.CV_16S), half, interpolation=cv.INTER_AREA)
        r, g, b = cv.split(np.abs(cv.GaussianBlur(change.astype(np.float32), (0, 0), .7)))
        shade = cv.max(cv.max(r, g), b)
        # What remains over most of the picture is noise as well: take it off.
        shade = np.maximum(shade**2-(2*np.median(shade[::2, ::2]))**2, 0)
        speed = cv.resize(cv.magnitude(*cv.split(flow)), half, interpolation=cv.INTER_AREA)
        return cv.resize(np.minimum(speed/FAST, 1)*shade/SHADE**2, (w, h), interpolation=cv.INTER_LINEAR)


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


def _ahead(make: Callable, items: Iterable) -> Iterator[tuple]:
    """Yield (item, make(item)). The next make() runs while the caller uses this one."""
    with ThreadPoolExecutor(1) as pool:
        last = None
        for item in items:
            coming = item, pool.submit(make, item)
            if last:
                yield last[0], last[1].result()
            last = coming
        if last:
            yield last[0], last[1].result()


def upscale_clip(frames: Iterable[np.ndarray], scale: int, methods: Iterable[str], strength: float,
                 net: FrameNet | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (method, frame), each method in frame order.

    The AI methods share one network pass, so comparing them costs little more
    than running one. The GPU works on the next frame while the CPU fuses.
    """
    methods = tuple(dict.fromkeys(methods))
    if not methods or any(m not in VIDEO_METHODS for m in methods):
        raise ValueError('Phương pháp phóng video không hợp lệ.')
    ready: deque = deque()

    def upscaled():
        if methods == ('vsr_bicubic',):
            pairs = ((low, None) for low in frames)
        else:
            ai = net or FrameNet()
            pairs = _ahead(lambda low: ai.upscale(low, scale, strength), frames)
        for low, high in pairs:
            if 'vsr_bicubic' in methods:
                ready.append(('vsr_bicubic', interpolate(low, scale)))
            if 'vsr_frame' in methods:
                ready.append(('vsr_frame', high))
            yield low, high

    source = upscaled()
    for item in fuse(source, scale) if 'vsr_fusion' in methods else source:
        while ready:
            yield ready.popleft()
        if 'vsr_fusion' in methods:
            yield 'vsr_fusion', item
    while ready:
        yield ready.popleft()
