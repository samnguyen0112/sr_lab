"""Estimate the length and direction of straight camera shake from one photo.

A straight blur multiplies the photo's spectrum by |sinc|, which leaves dark
parallel stripes: their spacing gives the length, their direction the angle.
The averaged log spectrum is compared with the stripes of every candidate blur.
"""
from __future__ import annotations

from functools import lru_cache
from math import ceil, cos, radians, sin

import cv2 as cv
import numpy as np

from srlab.image.deblur import make_psf

MIN_LENGTH, MAX_LENGTH = 3, 30
_N = 128
_WINDOWS = 14  # per axis; keeps the cost flat for large photos
_FLOOR = .02   # stripes never reach zero in noisy, compressed photos

_F = np.fft.fftshift(np.fft.fftfreq(_N))
_FX, _FY = np.meshgrid(_F, _F)
_RING = np.rint(np.hypot(_FX, _FY)*_N).astype(int)
# Skip the two axes, where photo borders, JPEG blocks and upright objects sit.
_BAND = ((_RING > .035*_N) & (_RING < .36*_N) &
         (np.abs(_FX) > 1.5/_N) & (np.abs(_FY) > 1.5/_N))
_RINGS = _RING[_BAND]
_COUNT = np.maximum(np.bincount(_RINGS), 1)


def _directional(log_power: np.ndarray) -> np.ndarray:
    """Remove the mean of every ring, then normalise: only direction is left."""
    v = log_power[_BAND]
    v = v - (np.bincount(_RINGS, v)/_COUNT)[_RINGS]
    return (v/np.sqrt(np.sum(v*v) + 1e-9)).astype(np.float32)


def _template(length: float, angle: float) -> np.ndarray:
    psf = make_psf(0, length, angle)
    grid = np.zeros((_N, _N))
    grid[:psf.shape[0], :psf.shape[1]] = psf
    return _directional(np.log(np.abs(np.fft.fftshift(np.fft.fft2(grid)))**2 + _FLOOR))


@lru_cache(maxsize=1)
def _bank():
    keys = [(n, a) for n in range(MIN_LENGTH, MAX_LENGTH+1) for a in range(0, 180, 5)]
    return keys, np.stack([_template(*k) for k in keys])


def _log_spectrum(gray: np.ndarray) -> np.ndarray | None:
    h, w = gray.shape
    if min(h, w) < _N:
        return None
    window = np.outer(np.hanning(_N), np.hanning(_N))
    starts = [np.unique(np.linspace(0, n-_N, min(_WINDOWS, max(1, 2*n//_N-1))).astype(int)) for n in (h, w)]
    total, used = np.zeros((_N, _N)), 0
    for y in starts[0]:
        for x in starts[1]:
            patch = gray[y:y+_N, x:x+_N].astype(np.float32)
            spread = float(patch.std())
            if spread < 4:  # sky, wall: nothing but noise
                continue
            power = np.abs(np.fft.fft2((patch-patch.mean())*window))**2
            total += np.log(power/spread**2 + 1e-3)
            used += 1
    if not used:
        return None
    return cv.GaussianBlur(np.fft.fftshift(total/used), (3, 3), .7)


def estimate_motion(gray: np.ndarray) -> tuple[int, int, float] | None:
    """Best (length px, angle °, match 0–1), or None without usable texture.

    Angles follow make_psf: 0 is horizontal, 90 vertical, clockwise. Always
    returns the best candidate, so the caller must judge the match value.
    """
    spectrum = _log_spectrum(gray)
    if spectrum is None:
        return None
    seen = _directional(spectrum)
    keys, bank = _bank()
    length, angle = keys[int(np.argmax(bank @ seen))]
    fine = [(n, a) for n in range(max(MIN_LENGTH, length-1), min(MAX_LENGTH, length+1)+1)
            for a in range(angle-4, angle+5)]
    scores = [float(_template(*k) @ seen) for k in fine]
    best = int(np.argmax(scores))
    return fine[best][0], fine[best][1] % 180, scores[best]


def echo(gray: np.ndarray, length: float, angle: float) -> float:
    """How alike the slopes along a path are one shake length apart, -1 to 1.

    A straight shake turns every edge into a ramp: the slope that starts it
    returns with the opposite sign one length further on, so the value is below
    0. A sharp picture mixed with a shaken one, as flash makes, has no such pair.
    """
    a = gray.astype(np.float32)
    c, s = cos(radians(angle)), sin(radians(angle))

    def moved(x, d):
        return cv.warpAffine(x, np.float32([[1, 0, -d*c], [0, 1, -d*s]]), x.shape[::-1], borderMode=cv.BORDER_REFLECT_101)
    slope = moved(a, .75)-moved(a, -.75)
    edge = ceil(length)+2
    inside = np.s_[edge:-edge, edge:-edge]
    here, there = slope[inside], moved(slope, length)[inside]
    return float((here*there).mean()/((here*here).mean()+1e-6)) if here.size else 0.
