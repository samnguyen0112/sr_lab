"""Native-grid, non-generative finishes for display-referred RGB photos."""
from math import ceil

import cv2 as cv
import numpy as np


MODES = ("portrait", "landscape", "phone")
_TILE = 448
_HALO = 20  # max of guided filter 2*8 px and local activity support
_BORDER = cv.BORDER_REFLECT_101


def _ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _mean(x, r):
    return cv.boxFilter(x, -1, (2*r+1, 2*r+1), borderType=_BORDER)


def _guided(y, radius, epsilon):
    """Self-guided base: local linear fit, averaged over overlapping windows."""
    mu = _mean(y, radius)
    var = np.maximum(_mean(y*y, radius) - mu*mu, 0.0)
    a = var / (var + epsilon*epsilon)
    return _mean(a, radius)*y + _mean((1-a)*mu, radius)


def _noise(rgb):
    # Robust full-frame scalar, from a bounded sample of 2×2 diagonal
    # high-pass responses. Structures can also produce a response; the
    # estimate intentionally biases an uncertain case toward less gain.
    h, w = rgb.shape[:2]
    if min(h, w) < 3:
        return 0.0, 0.0
    dy, dx = max(2, ceil(h/232)), max(2, ceil(w/232))

    def sample(i, j):
        return rgb[i:h-1+i:dy, j:w-1+j:dx].astype(np.float32)

    def robust_sigma(hh):
        return float(np.clip(np.median(np.abs(hh - np.median(hh)))/.67449, 0, 24))

    rgb_hh = .5*(sample(0, 0) - sample(0, 1) - sample(1, 0) + sample(1, 1))
    y_hh = cv.cvtColor(rgb_hh, cv.COLOR_RGB2GRAY)
    color_hh = rgb_hh - y_hh[..., None]
    return robust_sigma(y_hh), max(robust_sigma(color_hh[..., i]) for i in range(3))


def _skinlike(rgb, y):
    # Soft, intentionally conservative warm-hue protection, not a detector:
    # brick, wood and warm skies can also be selected. It does not identify
    # people or alter facial geometry. Includes darker tones via relative
    # channel spacing and a wide luminance gate.
    r, g, b = (rgb[..., i] for i in range(3))
    red, yellow = r-g, g-b
    spread = np.maximum(r-b, 1)
    ratio = red / spread
    return (_ramp(red, 2, 12) * _ramp(yellow, -1, 8) *
            _ramp(ratio, .19, .37) * (1-_ramp(ratio, .74, .94)) *
            _ramp(y, 10, 34) * (1-_ramp(y, 217, 247)))


def _threshold(band, threshold, limit):
    return np.sign(band) * np.clip(np.abs(band) - threshold, 0, limit)


def _fit_gamut(pixels, shift):
    # Scale the pixel's correction as a whole if any channel would clip.
    # A luma-only correction then moves R/G/B together.
    allowed = np.where(shift >= 0, 255-pixels, pixels)
    ratio = np.minimum(allowed / np.maximum(np.abs(shift), 1e-6), 1)
    ratio = np.where(shift == 0, 1, ratio)
    corrected = pixels + shift*ratio.min(axis=2, keepdims=True)
    return np.clip(np.rint(corrected), 0, 255).astype(np.uint8)


def _profile_tile(tile, mode, strength, noise, chroma_noise):
    p = tile.astype(np.float32)
    y = cv.cvtColor(p, cv.COLOR_RGB2GRAY)
    small = _guided(y, 2, 7.0 + .38*noise)
    level = _guided(y, 8, 15.0 + .35*noise)
    fine = y - small
    mid = small - level
    mu = _mean(small, 3)
    contrast = np.sqrt(np.maximum(_mean(small*small, 3)-mu*mu, 0))
    activity = _ramp(contrast, 1.3+.56*noise, 7.5+.74*noise)
    activity *= 1-.72*_ramp(contrast, 20, 47)
    safe = _ramp(y, 5, 30) * (1-_ramp(y, 208, 250))
    skin = _skinlike(p, y)
    tone_mask = _ramp(level, 7, 29) * (1-_ramp(level, 178, 244))
    pre_gate = 1-.78*_ramp(noise, 3.5, 13.0)
    mid_detail = _threshold(mid, .9+.23*noise, 14)
    fine_detail = _threshold(fine, .8+.39*noise, 10)

    if mode == "portrait":
        # Gentle midtone lift, microdetail left alone on warm hues. Slight
        # noise attenuation in low-texture areas, capped to keep pores/fabric.
        quiet = 1-_ramp(contrast, 1.8+.50*noise, 7.0+.55*noise)
        smooth = np.clip(fine, -4, 4) * .32*_ramp(noise, .7, 5.0)
        tone = 4.1 * tone_mask * (1-.30*skin)
        details = pre_gate * activity * (1-.88*skin) * (.35*fine_detail+.19*mid_detail)
        delta = safe*(tone + details - quiet*smooth)
        return _fit_gamut(p, strength*delta[..., None])

    if mode == "landscape":
        # Moderate fine/medium contrast on textured foliage/rock; avoid a
        # global edge boost. Restrained chroma expansion on mid-saturation.
        tone = 2.9*tone_mask * np.clip((level-111)/72, -1, 1)
        details = pre_gate*activity*(1-.70*skin) * (.56*fine_detail+.58*mid_detail)
        saturation = p.max(axis=2) - p.min(axis=2)
        color = safe*(1-.95*skin)*_ramp(saturation, 8, 26)*(1-_ramp(saturation, 95, 165))
        color *= 1-.96*_ramp(chroma_noise, 1.8, 6.5)
        delta = safe*(tone + details)
        shift = delta[..., None] + .065*color[..., None]*(p-y[..., None])
        return _fit_gamut(p, strength*shift)

    # Smartphone JPEG/noisy shot: bounded shadow lift, noise suppression
    # based on the observed fine residual, and mild detail only when clean.
    quiet = (1-_ramp(contrast, 2.7+.63*noise, 11+.70*noise))
    flash_safe = _ramp(level, 10, 31) * (1-_ramp(level, 72, 158))
    tone = 7.4 * flash_safe
    smooth = np.clip(fine, -18, 18) * .85*_ramp(noise, .65, 6.5) * quiet
    details = .24 * pre_gate * activity * (1-.68*skin) * mid_detail
    delta = safe*(tone + details - smooth)
    chroma = p - y[..., None]
    chroma_detail = chroma - cv.GaussianBlur(chroma, (5, 5), .85, borderType=_BORDER)
    # High chroma-frequency energy can mean real isoluminant boundaries.
    # Limit suppression there rather than bleeding color across them.
    color_edge = np.max(np.abs(chroma_detail), axis=2)
    speckle = (safe*quiet*_ramp(chroma_noise, .65, 4.0) *
               (1-_ramp(_mean(color_edge, 1), 9, 21)) * (1-.38*skin))
    shift = delta[..., None] - .50*speckle[..., None]*np.clip(chroma_detail, -12, 12)
    return _fit_gamut(p, strength*shift)


def profile_rgb(rgb: np.ndarray, mode: str, strength: float) -> np.ndarray:
    """Finish an 8-bit RGB image on the same pixel grid; strength is 0–1.

    No geometric, face restoration, segmentation or generative transforms.
    Alpha is intentionally external to this RGB routine; callers should not
    assume it understands colors hidden below a transparency edge.
    """
    if (mode not in MODES or not 0 <= strength <= 1 or
            not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or
            rgb.dtype != np.uint8 or not rgb.size):
        raise ValueError("Cần ảnh RGB 8-bit, cấu hình hợp lệ và cường độ trong khoảng 0–1.")
    if not strength:
        return rgb.copy()
    n, nc = _noise(rgb)
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    for y in range(0, h, _TILE):
        for x in range(0, w, _TILE):
            y0, x0 = max(0, y-_HALO), max(0, x-_HALO)
            ye, xe = min(h, y+_TILE), min(w, x+_TILE)
            part = _profile_tile(rgb[y0:ye+_HALO, x0:xe+_HALO], mode, strength, n, nc)
            out[y:ye, x:xe] = part[y-y0:ye-y0, x-x0:xe-x0]
    return out
