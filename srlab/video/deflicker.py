"""Remove light flicker from a clip: mains lamps, jumping exposure, time-lapse.

Two passes. measure() follows the motion from each frame to the next on small
copies and notes how much brighter or darker the same spots became, for every
line of the picture: a phone sensor reads line by line, so a lamp that pulses
100 times a second shows up as moving bands. Where parts of the picture differ
beyond that (two rooms, two lamps, old film), a coarse grid of areas is noted
too. Summing the changes gives the light curve of every line and area. The
returned Correction scales each to the local average of its curve, so slow
changes stay and fast ones go.

Lights switched on and scene cuts split the clip: nothing is averaged across.
"""
from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from srlab.core.runtime import THREADS, step

SIGMA = 5          # frames; mains flicker at 24–60 fps repeats every 3–6 frames
_REACH = 3*SIGMA
_SIDE = 160        # the small copies' longer side
_DARK, _BRIGHT = 12, 243   # levels outside say little about the light
_HOT = 245.        # from here to white the pixel may be clipped: darken it less and less
_SAME_SCENE = .35  # similarity after alignment; tests: cuts ≤ 0.23, same scene ≥ 0.58
_FAINT = 4.        # squared grey levels; detail this weak cannot be followed
_SPREAD = .08      # log brightness; rows more uneven than this are not trusted
_SWITCH = .2       # log brightness step that counts as a light switched on or off
_BANDS = .01       # log brightness; tests: real bands ≥ 0.07, passing objects ≤ 0.015
_GRID = 6          # cells per side for light that differs across the picture
_CELL = 16         # samples per side of a cell
_AREAS = .006      # log brightness; areas are treated separately only above this
_STRIP = 64        # lines corrected at a time


@dataclass
class _Link:
    """Change from one frame to the next. Index 0 is per row, 1 per column."""
    light: tuple[np.ndarray, np.ndarray]  # log brightness ratio, (lines, 3)
    whole: np.ndarray                     # the same for the whole picture, (3,)
    area: np.ndarray                      # what each part of the picture adds to that, (_GRID, _GRID, 3)
    shift: tuple[float, float]            # how far the picture moved, in lines
    same: float                           # 1 for the same scene, near 0 across a cut


def _texture(gray: np.ndarray) -> np.ndarray:
    """Detail without smooth light, so moving bands are not mistaken for motion."""
    gray = gray.astype(np.float32)
    return gray-cv.blur(gray, (15, 15))


def _middle(values: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median along the last axis but one, and how far to trust it (0-1).

    Light changes a neighbourhood evenly. Something passing by does not: its
    ratios are widely spread and get little trust.
    """
    count = use.sum(axis=-2)
    order = np.sort(np.where(use, values, np.inf), axis=-2)
    low, middle, high = (
        np.where(count > 0, np.take_along_axis(order, np.minimum(count*k//4, np.maximum(count-1, 0))[..., None, :], -2)[..., 0, :], 0)
        for k in (1, 2, 3))
    trust = count/use.shape[-2]/(1+((high-low)/_SPREAD)**2)
    return middle.astype(np.float32), trust.astype(np.float32)


def _per_line(ratio: np.ndarray, use: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """Median of every row, smoothed. Rows without a clear answer follow the whole picture."""
    middle, trust = _middle(ratio-whole, use)
    blur = {'ksize': (0, 0), 'sigmaX': 1e-3, 'sigmaY': .025*len(use), 'borderType': cv.BORDER_REPLICATE}
    return whole+cv.GaussianBlur(trust*middle, **blur)/(cv.GaussianBlur(trust, **blur)+.05)


def _per_area(ratio: np.ndarray, use: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """Median of every cell of a coarse grid, beyond the change of the whole picture."""
    # Stretched so that all cells hold the same number of pixels and can be sorted together.
    side = _GRID*_CELL
    rest = cv.resize(ratio-whole, (side, side), interpolation=cv.INTER_NEAREST)
    seen = cv.resize(np.uint8(use), (side, side), interpolation=cv.INTER_NEAREST) > 0
    cells = [a.reshape(_GRID, _CELL, _GRID, _CELL, 3).swapaxes(1, 2).reshape(_GRID, _GRID, -1, 3) for a in (rest, seen)]
    middle, trust = _middle(*cells)
    blur = {'ksize': (3, 3), 'sigmaX': .7, 'borderType': cv.BORDER_REPLICATE}
    return cv.GaussianBlur(trust*middle, **blur)/(cv.GaussianBlur(trust, **blur)+.05)


class _Follower:
    """Compare every frame with the one before it."""

    def __init__(self):
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.last = self.grid = None

    def __call__(self, frame: np.ndarray) -> _Link | None:
        k = min(1., _SIDE/max(frame.shape[:2]))
        size = [max(16, round(n*k)) for n in frame.shape[1::-1]]
        now = cv.resize(frame, size, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(now, cv.COLOR_RGB2GRAY)
        detail = _texture(gray)
        last, self.last = self.last, (now, detail, cv.convertScaleAbs(detail, alpha=2, beta=128))
        if last is None:
            w, h = size
            self.grid = np.dstack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
            return None
        before, detail_before, guide = last
        moved = self.flow.calc(guide, self.last[2], None)
        # A blank wall gives no motion to follow: borrow it from the detailed parts, if any.
        energy = cv.blur(detail_before**2, (15, 15))
        detailed = energy > 2*_FAINT
        typical = np.median(moved[detailed], axis=0) if detailed.mean() > .02 else np.zeros(2, np.float32)
        moved = typical+(moved-typical)*(energy/(energy+_FAINT))[..., None]
        x, y = cv.split(self.grid+moved)
        after = cv.remap(now, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        inside = (x >= 0) & (y >= 0) & (x <= size[0]-1) & (y <= size[1]-1)
        use = inside[..., None] & (np.minimum(before, after) > _DARK) & (np.maximum(before, after) < _BRIGHT)
        # Slight blur: single dark pixels only take whole levels, too coarse for a ratio.
        ratio = np.log(np.maximum(cv.blur(np.float32(after), (5, 5)), 1)/np.maximum(cv.blur(np.float32(before), (5, 5)), 1))
        whole = np.array([np.median(ratio[..., c][use[..., c]]) if use[..., c].sum() > 50 else 0. for c in range(3)],
                         np.float32)
        rows = _per_line(ratio, use, whole)
        columns = _per_line(ratio.transpose(1, 0, 2), use.transpose(1, 0, 2), whole)
        area = _per_area(ratio, use, whole)
        # Undo the light change, then see whether both frames show the same things.
        level = cv.convertScaleAbs(after*np.exp(-rows)[:, None])
        a, b = detail_before[inside], _texture(cv.cvtColor(level, cv.COLOR_RGB2GRAY))[inside]
        same = float(((a*b).mean()+1)/((a*a+b*b).mean()/2+1)) if a.size > 50 else 0.
        shift = [float(np.median(moved[..., c][inside])) if a.size else 0. for c in (1, 0)]
        return _Link((rows, columns), whole, area, tuple(shift), same)


def _breaks(links: list[_Link]) -> list[int]:
    """Frames that start a new scene or a new light level, plus both ends.

    A light switched on is one jump that lasts. In a flickering clip other jumps
    of similar size are close by, so there it is not called a switch.
    """
    count = len(links)+1
    curve = np.concatenate([[0], np.cumsum([link.whole.mean() for link in links])])
    jumps = np.abs(np.diff(curve))  # jumps[t-1] leads to frame t
    starts = [0]
    for t in range(1, count):
        new = links[t-1].same < _SAME_SCENE
        if not new and t-starts[-1] >= 3 and count-t >= 3:
            lasting = abs(np.median(curve[t:t+5])-np.median(curve[max(starts[-1], t-5):t]))
            nearby = np.concatenate([jumps[max(starts[-1], t-1-_REACH):t-1], jumps[t:t+_REACH]])
            new = lasting > _SWITCH and jumps[t-1] > max(lasting/2, 2*nearby.max())
        if new:
            starts.append(t)
    return starts+[count]


def _weights(offsets: np.ndarray) -> np.ndarray:
    """Weights that read a straight line, fitted with a Gaussian window, at offset 0.

    In the middle of a clip this is a plain Gaussian average. Near an end, where
    only one side exists, the line keeps a steady brightening from being bent.
    """
    g = np.exp(-.5*(offsets/SIGMA)**2)
    a, b, c = g.sum(), (g*offsets).sum(), (g*offsets**2).sum()
    spread = a*c-b*b
    return g*(c-b*offsets)/spread if spread > 1e-6 else g/a


def _gains(changes: list[np.ndarray], shifts: np.ndarray, ends: list[int]) -> np.ndarray:
    """Log gain per frame that brings every spot of a light map to its local average.

    changes[k] is the map (rows, columns, 3) of the change from frame k to k+1 and
    shifts[k] how far the picture moved meanwhile, as (x, y) in cells of that map.
    """
    rows, columns = changes[0].shape[:2]
    home = np.dstack(np.meshgrid(np.arange(columns, dtype=np.float32), np.arange(rows, dtype=np.float32)))
    changes = [change.astype(np.float32) for change in changes]
    gains = np.zeros((len(changes)+1, rows, columns, 3), np.float32)
    for first, stop in zip(ends, ends[1:]):
        for t in range(first, stop):
            step()  # takes a while for a long clip; Stop works here too
            low, high = max(first, t-_REACH), min(stop, t+_REACH+1)
            weight = _weights(np.arange(low, high)-float(t))
            for way, frames in ((1, range(t+1, high)), (-1, range(t-1, low-1, -1))):
                light, at = np.zeros_like(gains[t]), home
                for j in frames:
                    k = min(j, j-way)
                    if way < 0:
                        at = at-shifts[k]
                    change = cv.remap(changes[k], at, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
                    light = light+way*change
                    if way > 0:
                        at = at+shifts[k]
                    gains[t] += weight[j-low]*light
    return gains


class Correction:
    def __init__(self, *gains: np.ndarray):
        """Log gain maps (frame, rows, columns, 3) of any size; their effects add up."""
        self._gains = gains
        size = [max(g.shape[axis] for g in gains) for axis in (2, 1)]
        self.amount = float(np.mean([np.abs(sum(cv.resize(g[t], size) for g in gains)).mean()
                                     for t in range(len(gains[0]))]))  # mean distance from the local average, 0.05 = 5%

    def __call__(self, index: int, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        # Stretched to full width here, to full height strip by strip: a 4K map would not fit the cache.
        maps = [np.exp(g[min(index, len(g)-1)]) for g in self._gains]
        maps = [cv.resize(m, (width, len(m)), interpolation=cv.INTER_LINEAR) if m.shape[1] > 1 else m for m in maps]
        out = np.empty_like(frame)

        def strip(top: int) -> None:
            part = np.s_[top:top+_STRIP]
            old = frame[part].astype(np.float32)
            new = old.copy()
            for m in maps:
                at = np.clip((np.arange(top, top+len(old))+.5)*len(m)/height-.5, 0, len(m)-1)
                above = np.minimum(at.astype(int), max(0, len(m)-2))
                share = (at-above).astype(np.float32)[:, None, None]
                new *= m[above]*(1-share)+m[np.minimum(above+1, len(m)-1)]*share
            hot = np.clip((old-_HOT)/(255-_HOT), 0, 1)
            new += np.maximum(old-new, 0)*hot
            out[part] = np.clip(np.rint(new), 0, 255)

        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(strip, range(0, height, _STRIP)))
        return out


def measure(frames: Iterable[np.ndarray]) -> Correction:
    """First pass over the clip. Call the result with (index, frame) in the second."""
    follow = _Follower()
    links = [link for link in map(follow, frames) if link is not None]
    if not links:
        return Correction(np.zeros((1, 1, 1, 3), np.float32))
    ends = _breaks(links)
    size = np.array([[len(link.light[1]), len(link.light[0])] for link in links], np.float32)
    shifts = np.array([link.shift[::-1] for link in links], np.float32)
    # Bands lie along the sensor's lines: across a landscape clip, upright in a portrait one.
    # They fill the picture, so a median over all lines tells them from something passing by.
    strength = [float(np.median([np.abs(link.light[axis]-link.whole).mean(axis=1) for link in links])) for axis in (0, 1)]
    axis = int(strength[1] > strength[0])
    areas = [link.area for link in links]
    if strength[axis] > _BANDS:
        lines = [link.light[axis][:, None] if axis == 0 else link.light[axis][None] for link in links]
        # A line already carries what its cells have in common; keep only how they differ.
        areas = [area-area.mean(axis=1-axis, keepdims=True) for area in areas]
    else:
        lines = [link.whole[None, None] for link in links]
    maps = [_gains(lines, shifts, ends)]
    if float(np.median([np.median(np.abs(area).mean(axis=2)) for area in areas])) > _AREAS:
        maps.append(_gains(areas, shifts/size*_GRID, ends))
    return Correction(*maps)
