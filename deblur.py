"""Native-resolution non-blind deconvolution of display-referred RGB photos.

The PSF assumes one spatially invariant Gaussian OR a straight camera path.
An incorrect PSF can make things worse. There is no resize, neural model,
blind kernel estimation, or guarantee of reconstructing missing information.
"""
from math import ceil, cos, isfinite, radians, sin

import cv2 as cv
import numpy as np


_TILE = 512
_BORDER = cv.BORDER_REFLECT_101


def make_psf(blur: float = 1.2, motion: float = 0.0, angle: float = 0.0) -> np.ndarray:
    """Return a centered, unit-mass PSF suitable for cv.filter2D.

    blur: Gaussian sigma in input pixels. Positive motion replaces the
    Gaussian by a line of that length in pixels. Positive angles go clockwise
    from the horizontal axis (image coordinates). Length 1 is the identity.
    """
    if (not 0 <= blur <= 5 or not (motion == 0 or 1 <= motion <= 31)
            or not isfinite(angle)):
        raise ValueError('Thông số nhòe không hợp lệ.')
    if not motion:
        if not blur:
            return np.ones((1, 1), dtype=np.float32)
        radius = ceil(4 * blur)
        g = cv.getGaussianKernel(2 * radius + 1, blur, cv.CV_64F)
        return (g @ g.T).astype(np.float32)

    # Fractional lengths blend two adjacent exposure lengths. Each sample
    # distributes mass bilinearly to adjacent pixel centers (no snapped angle).
    radius = ceil((motion - 1) / 2)
    psf = np.zeros((2 * radius + 1,) * 2, dtype=np.float64)
    theta = radians(angle % 180)
    n = int(motion)
    for length, weight in ((n, n + 1 - motion), (n + 1, motion - n)):
        if not weight:
            continue
        t = np.arange(length, dtype=np.float64) - (length - 1) / 2
        x = np.clip(radius + t * cos(theta), 0, 2 * radius)
        y = np.clip(radius + t * sin(theta), 0, 2 * radius)
        x0, y0 = x.astype(int), y.astype(int)
        for i, a in enumerate((1 - (x - x0), x - x0)):
            for j, b in enumerate((1 - (y - y0), y - y0)):
                np.add.at(psf, (np.minimum(y0 + j, 2 * radius),
                                np.minimum(x0 + i, 2 * radius)), weight * a * b / length)
    psf = (psf + psf[::-1, ::-1]) * 0.5
    return (psf / psf.sum()).astype(np.float32)


def _noise_sigma(rgb):
    """MAD of a unit-norm diagonal high-pass, sampled on a fixed-size grid."""
    h, w = rgb.shape[:2]
    if min(h, w) < 2:
        return 0.0
    sy, sx = max(2, ceil(h / 256)), max(2, ceil(w / 256))

    def sample(i, j):
        a = rgb[i:h - 1 + i:sy, j:w - 1 + j:sx]
        return cv.cvtColor(a.astype(np.float32), cv.COLOR_RGB2GRAY)

    hh = (sample(0, 0) + sample(1, 1) - sample(0, 1) - sample(1, 0)) * 0.5
    return float(np.median(np.abs(hh))) / 0.67449


def _inverse_kernel(psf, radius, noise):
    """Wiener-type inverse, built once on a bounded FFT grid, not on the photo."""
    n = 1 << (4 * radius).bit_length()
    grid = np.zeros((n, n), np.float64)
    r = psf.shape[0] // 2
    grid[:2 * r + 1, :2 * r + 1] = psf
    h = np.fft.rfft2(np.roll(grid, (-r, -r), (0, 1)))
    # A nonzero floor prevents division at zeros of the motion transfer
    # function. More regularization at high frequencies and in noisy photos.
    fy = np.sin(np.pi * np.fft.fftfreq(n)) ** 2
    prior = fy[:, None] + fy[None, :n // 2 + 1]
    k = 0.004 + 0.001 * min(noise, 15.0) ** 2
    wiener = h.conj() / (np.abs(h) ** 2 + k * (1 + 2 * prior))
    impulse = np.fft.fftshift(np.fft.irfft2(wiener))
    keep = slice(n // 2 - radius, n // 2 + radius + 1)
    kernel = impulse[keep, keep]
    # Smoothly discard distant tails instead of wrapping image boundaries.
    u = np.abs(np.arange(-radius, radius + 1)) / radius
    window = np.cos(np.pi * np.maximum(0, u - 0.5)) ** 2
    kernel *= np.outer(window, window)
    return (kernel / kernel.sum()).astype(np.float32)  # unit DC gain


def _restore_tile(patch, kernel, size, noise, strength):
    y = cv.cvtColor(patch.astype(np.float32), cv.COLOR_RGB2GRAY)
    # A real, centrosymmetric PSF and regularizer give an even inverse kernel;
    # OpenCV's correlation is equivalent to convolution here.
    delta = cv.filter2D(y, -1, kernel, borderType=_BORDER) - y
    # Limit ringing using the local range and suppress amplification in
    # low-contrast areas. Apply the same correction to R, G, B for stable hue.
    footprint = np.ones((size, size), dtype=np.uint8)
    sm = cv.GaussianBlur(y, (5, 5), 0.8, borderType=_BORDER)
    lo = cv.erode(sm, footprint, borderType=_BORDER)
    hi = cv.dilate(sm, footprint, borderType=_BORDER)
    span = hi - lo
    mask = np.clip((span - (1.5 + 1.6 * noise)) / (4 + 2 * noise), 0, 1)
    margin = 1.0 + 0.08 * span
    np.clip(delta, np.minimum(0, lo - y - margin),
            np.maximum(0, hi - y + margin), out=delta)
    np.clip(delta, -48, 48, out=delta)
    shift = np.rint(delta * mask * strength).astype(np.int16)
    return np.clip(patch + shift[..., None], 0, 255).astype(np.uint8)


def deblur_rgb(rgb: np.ndarray, strength: float, blur: float = 1.2,
               motion: float = 0.0, angle: float = 0.0) -> np.ndarray:
    """Return an independent uint8 RGB image on exactly the original grid.

    strength in [0, 1] scales the correction. For PSF units see make_psf.
    The caller handles EXIF orientation, input size limits and alpha itself.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8 or rgb.size == 0 or not 0 <= strength <= 1):
        raise ValueError('Cần ảnh RGB 8-bit và cường độ trong khoảng 0–1.')
    psf = make_psf(blur, motion, angle)
    if not strength or psf.size == 1:
        return rgb.copy()
    noise = _noise_sigma(rgb)
    radius = max(12, ceil(6 * motion if motion else 12 * blur))
    kernel = _inverse_kernel(psf, radius, noise)
    local = max(2, ceil(motion / 2 if motion else 2 * blur))
    halo = max(radius, local + 2)  # includes 5x5 smoothing before morphology
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    # Overlap-save: each retained pixel sees its full finite-support kernel.
    # Only original photo edges are reflected; temporary arrays stay tile-sized.
    for y in range(0, h, _TILE):
        for x in range(0, w, _TILE):
            y0, x0 = max(0, y - halo), max(0, x - halo)
            ye, xe = min(h, y + _TILE), min(w, x + _TILE)
            patch = rgb[y0:ye + halo, x0:xe + halo]
            tile = _restore_tile(patch, kernel, 2 * local + 1, noise, strength)
            out[y:ye, x:xe] = tile[y - y0:ye - y0, x - x0:xe - x0]
    return out
