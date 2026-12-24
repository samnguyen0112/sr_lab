"""Brighten faces and other dark places while bright ones stay as they are."""
from __future__ import annotations

import cv2 as cv
import numpy as np

TARGET = .60  # brightness (0-1) that dark places move toward
EDGE = .006  # variance from which a change in brightness counts as an edge
_STRIPE = 512


def _ramp(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)


def _base(gray: np.ndarray) -> np.ndarray:
    """Local brightness (0-1) that follows real edges: a self-guided filter (He et al. 2013).

    A plain blur would put a glow around a dark person in front of a bright wall.
    """
    y = gray.astype(np.float32)/255
    r = max(1, max(gray.shape)//40)

    def mean(x):
        return cv.blur(x, (2*r+1, 2*r+1), borderType=cv.BORDER_REFLECT_101)
    mu = mean(y)
    var = np.maximum(mean(y*y)-mu*mu, 0)
    a = var/(var+EDGE)
    return mean(a)*y+mean((1-a)*mu)


def _gain(base: np.ndarray, strength: float) -> np.ndarray:
    """How much to multiply by: 1 from mid-bright up, and 1 again in true black."""
    lift = np.clip((TARGET/np.maximum(base, .02))**(.95*strength), 1, 1+1.7*strength)
    return 1+(lift-1)*(1-_ramp(base, .42, .75))*_ramp(base, .03, .24)


def lift_rgb(rgb: np.ndarray, strength: float, clean: np.ndarray | None = None) -> np.ndarray:
    """Raise the shadows of an 8-bit RGB photo on the same grid; strength is 0-1.

    clean is a denoised copy to brighten instead. The brightness map always comes
    from rgb itself, so marking an area does not change what happens inside it.
    """
    source = rgb if clean is None else clean
    if not strength:
        return source.copy()
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    base = _base(gray)
    out = np.empty_like(rgb)
    for y in range(0, rgb.shape[0], _STRIPE):
        rows = slice(y, y+_STRIPE)
        p = source[rows].astype(np.float32)
        gain = _gain(base[rows], strength)
        # Small lights inside a dark place must not burn out.
        gain = 1+(gain-1)*(1-_ramp(p.max(axis=2), 150, 250))
        light = cv.cvtColor(p, cv.COLOR_RGB2GRAY)[..., None]
        # Colour grows a little less than light, or skin and colour specks turn garish.
        p = light*gain[..., None]+(p-light)*(gain**.75)[..., None]
        out[rows] = np.clip(np.rint(p), 0, 255)
    return out


def shadows_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Clean the grain first if there is any, since brightening would bring it out."""
    if not strength or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    from recommendations import grain_step
    level = grain_step(rgb)*min(1., strength/.55)
    clean = None
    if level:
        from ffdnet import ffdnet_rgb
        clean = ffdnet_rgb(rgb, level)
    return lift_rgb(rgb, strength, clean)
