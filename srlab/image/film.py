"""Film grain, added after everything else. It is a look, not a repair: it adds nothing to the detail.

Like on film, grain is the same for the three colours, strongest in the midtones and absent in pure
black and white. Its size follows the photo, so that a large and a small photo look alike on screen.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import step

_FULL = 24.       # grey levels of 255 (standard deviation, midtones) at 100%
_FINEST = .45     # px; anything finer is noise of single pixels
_LONG_SIDE = 3600 # px of photo per px of grain radius
_STRIPE = 512


def film_grain(rgb: np.ndarray, amount: float) -> np.ndarray:
    """amount from 0 to 1. The same photo always gets the same grain."""
    if amount <= 0:
        return rgb.copy()
    h, w = rgb.shape[:2]
    size = max(_FINEST, max(h, w)/_LONG_SIDE)
    edge = int(np.ceil(4*size))
    kernel = cv.getGaussianKernel(2*edge+1, size, cv.CV_32F)
    light = np.arange(256, dtype=np.float32)/255
    # The kernel averages the noise, which would weaken it by the sum of its squares.
    weight = np.sqrt(4*light*(1-light))*amount*_FULL/float((kernel**2).sum())
    noise = np.random.default_rng(int(rgb[::61, ::53].sum(dtype=np.int64))+h*w)
    ahead = noise.standard_normal((2*edge, w+2*edge), np.float32)
    out = np.empty_like(rgb)
    for y in range(0, h, _STRIPE):
        step(y, h)
        part = rgb[y:y+_STRIPE]
        # In stripes, so that a photo enlarged to 64 MP needs no more memory than a small one.
        field = np.vstack((ahead, noise.standard_normal((len(part), w+2*edge), np.float32)))
        ahead = field[-2*edge:].copy()
        grain = cv.sepFilter2D(field, cv.CV_32F, kernel, kernel)[edge:-edge, edge:-edge]
        shift = grain*weight[cv.cvtColor(part, cv.COLOR_RGB2GRAY)]
        out[y:y+_STRIPE] = np.clip(np.rint(part+shift[..., None]), 0, 255)
    step(h, h)
    return out
