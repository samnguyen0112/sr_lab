"""Native-resolution PSNR and SSIM on full-range BT.601 luma."""
from __future__ import annotations

import math

import cv2
import numpy as np


# Use bounded strips to avoid allocating several full-frame float64 maps.
_STRIPE_PIXELS = 256 * 1024
_RADIUS = 5
_C1, _C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2


def _luma(rgb: np.ndarray) -> np.ndarray:
    # Integer coefficients avoid tiny differences for colours with identical Y'.
    y = rgb[..., 0].astype(np.float64) * 299
    y += rgb[..., 1].astype(np.float64) * 587
    y += rgb[..., 2].astype(np.float64) * 114
    return y / 1000


def _ssim_sum(x: np.ndarray, y: np.ndarray, centers: slice) -> float:
    """Sum Wang et al. SSIM over valid 11×11 windows; population moments."""
    def smooth(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (11, 11), 1.5)[centers, _RADIUS:-_RADIUS]

    mx, my = smooth(x), smooth(y)
    vx = np.maximum(smooth(x * x) - mx * mx, 0.0)
    vy = np.maximum(smooth(y * y) - my * my, 0.0)
    cov = smooth(x * y) - mx * my
    luminance = (2 * mx * my + _C1) / (mx * mx + my * my + _C1)
    structure = (2 * cov + _C2) / (vx + vy + _C2)
    return float(np.clip(luminance * structure, -1, 1).sum())


def _scores(reference: np.ndarray, output: np.ndarray, s: int) -> dict:
    ref = reference[s:-s, s:-s]
    out = output[s:-s, s:-s]
    h, w = ref.shape[:2]
    r = _RADIUS
    rows = max(1, _STRIPE_PIXELS // w)
    squared_error = 0.0
    ssim_sum = 0.0
    windows = max(0, h - 2 * r) * max(0, w - 2 * r)

    for start in range(0, h, rows):
        stop = min(start + rows, h)
        # Overlap by the filter radius. Count each center and pixel just once.
        lo, hi = max(0, start - r), min(h, stop + r)
        x, y = _luma(ref[lo:hi]), _luma(out[lo:hi])
        core = slice(start - lo, stop - lo)
        squared_error += float(np.square(x[core] - y[core]).sum())
        first, last = max(start, r), min(stop, h - r)
        if windows and first < last:
            ssim_sum += _ssim_sum(x, y, slice(first - lo, last - lo))

    mse = squared_error / (h * w)
    return {
        "psnr": 10 * math.log10(255 ** 2 / mse) if mse else None,
        "psnr_infinite": mse == 0,
        "ssim": (ssim_sum / windows if mse else 1.0) if windows else None,
    }

