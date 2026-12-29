"""Brighten faces and other dark places while bright ones stay as they are."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import aside, step

TARGET = .60  # brightness (0-1) that dark places move toward
EDGE = .006  # variance from which a change in brightness counts as an edge
_STRIPE = 512
_PART = 320     # grain is judged on parts of this size
_LIFTED = 1.2   # and only where the photo gets this many times brighter
_VISIBLE = .7   # grey levels of texture after brightening; below that there is nothing to clean
_LIGHT = .1     # takes away compression marks and costs no detail
_CAREFUL = .2   # at least this much for clear grain that is mixed with texture
_HEAVY = 2.5, 2.75  # grain levels between which half, then all of the strength the photo needs is right
_MOST = .6
_CALM = .35     # share of the lifted places that is looked at: those with the least grain or texture
_LEFT = .4      # grain leaves less than this of the texture behind
_FLAT = .4      # of the steepest step: from there on more cleaning removes little (see superres)
_MARGIN = 1.1   # a trace of clumped grain looks worse than slightly smoother walls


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
    step()
    mu = mean(y)
    step()
    var = np.maximum(mean(y*y)-mu*mu, 0)
    a = var/(var+EDGE)
    step()
    first = mean(a)*y
    step()
    return first+mean((1-a)*mu)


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
        step()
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


def _parts(lift: np.ndarray) -> list[tuple[slice, slice]]:
    """Where to judge the grain: all of a small photo, else the most lifted part of each quarter."""
    h, w = lift.shape
    if max(h, w) <= 2*_PART:
        return [np.s_[:, :]]
    best = {}
    for y in range(0, max(1, h-_PART+1), _PART):
        for x in range(0, max(1, w-_PART+1), _PART):
            part = np.s_[y:y+_PART, x:x+_PART]
            quarter = (2*y+_PART > h, 2*x+_PART > w)
            best[quarter] = max(best.get(quarter, (-1.,)), (float(lift[part].mean()), y, x))
    return [np.s_[y:y+_PART, x:x+_PART] for _, y, x in best.values()]


def grain_step(rgb: np.ndarray, strength: float) -> float:
    """FFDNet strength to use before brightening, which brings out even faint grain.

    The strengths are tried where the photo gets brighter, and the texture left
    in calm spots is measured as it looks afterwards. Real texture mostly stays,
    so then only a light cleaning is safe. See docs/NGHIEN-CUU.md.
    """
    from srlab.image.ffdnet import ffdnet_rgb
    from srlab.image.recommendations import grain_dose
    from srlab.image.superres import around, flat_from
    if not strength or min(rgb.shape[:2]) < 3:
        return 0.
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    gain = _gain(_base(gray), strength)

    def power(plane):
        return around((plane-cv.GaussianBlur(plane, (0, 0), 3))**2)
    with aside():
        parts = [(np.ascontiguousarray(rgb[p]), gain[p]) for p in _parts((gain-1)*(gray > 10))]

        def lifted(k):
            return [cv.cvtColor(ffdnet_rgb(a, k), cv.COLOR_RGB2GRAY)*g for a, g in parts]
        tried = {k: lifted(k) for k in (0., .5)}
        before = tried[0.]
        there = np.concatenate([(around(g) > _LIFTED) & (around(y/g) > 10) for y, (_, g) in zip(before, parts)])
        if not there.any():
            return 0.
        removed = np.concatenate([power(y-z) for y, z in zip(before, tried[.5])])
        there &= removed <= np.quantile(removed[there], _CALM)

        def rough(k):
            # The median: a few leaves or edges among the calm spots must not count.
            planes = tried.get(k) or lifted(k)
            return float(np.sqrt(np.median(np.concatenate([power(y) for y in planes])[there])))
        if rough(0.) < _VISIBLE:
            return 0.
        found = _LIGHT
        if rough(.5) < _LEFT*rough(0.):
            found = min(_MOST, max(_LIGHT, _MARGIN*(flat_from(rough, _FLAT, _MOST)[0] or _MOST)))
    # Clear grain may be mixed with texture, or so strong that .5 left much of it.
    needed, level = grain_dose(rgb, gray)
    if needed:
        found = max(found, _CAREFUL, needed*(.5+.5*float(_ramp(level, *_HEAVY))))
    return found


def shadows_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Clean the grain first if there is any, since brightening would bring it out."""
    if not strength or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    level = grain_step(rgb, strength)
    clean = None
    if level:
        from srlab.image.ffdnet import ffdnet_rgb
        clean = ffdnet_rgb(rgb, level)
    return lift_rgb(rgb, strength, clean)
