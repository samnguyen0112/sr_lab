"""Livelier light and colour, fitted to each photo. Changes no detail and keeps night scenes dark."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import step

# Oklab (Ottosson 2020): lightness and colour can be changed there without shifting the hue,
# which matters for blue skies. Lightness is 0-1, black to white.
_TO_CONE = np.array([[.4122214708, .5363325363, .0514459929],
                     [.2119034982, .6806995451, .1073969566],
                     [.0883024619, .2817188376, .6299787005]], np.float32)
_TO_LAB = np.array([[.2104542553, .7936177850, -.0040720468],
                    [1.9779984951, -2.4285922050, .4505937099],
                    [.0259040371, .7827717662, -.8086757660]], np.float32)
_FROM_CONE = np.linalg.inv(_TO_CONE).astype(np.float32)
_FROM_LAB = np.linalg.inv(_TO_LAB).astype(np.float32)
_GREY = np.arange(256)/255
_LINEAR = np.where(_GREY <= .04045, _GREY/12.92, ((_GREY+.055)/1.055)**2.4).astype(np.float32)

BLACK, WHITE = .21, .97  # where the darkest and brightest parts of a hazy photo should end up
STRETCH = .26            # and how much steeper that may make the photo at most
MIDDLE = .62             # brightness that the middle of a dull photo moves toward
NIGHT = .30, .50         # middle brightness from which a scene is meant to be dark, or is not
_LIFT = .046             # added to every photo that is neither dark nor very bright
_QUIET = .02             # detail fainter than this may be grain, so in dark places it must not grow
_DARK = .45, .65         # brightness up to which that holds fully, and from which not at all
_STRIPE = 512


def _ramp(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv.transform(np.cbrt(cv.transform(_LINEAR[rgb], _TO_CONE)), _TO_LAB)


def _light(lab: np.ndarray) -> np.ndarray:
    cone = cv.transform(lab, _FROM_LAB)
    return cv.transform(cone*cone*cone, _FROM_CONE)


def _curve(light: np.ndarray, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Brightness in, brightness out: use the full range, raise the middle, keep blacks black."""
    lo, mid, hi = (float(v) for v in np.percentile(light, (.5, 50, 99.5)))
    span = max(hi-lo, .2)
    x = np.linspace(0, 1, 1025, dtype=np.float32)
    down, up = (lo-min(lo, BLACK))*strength, (max(hi, WHITE)-hi)*strength
    # Within the limit, dark and bright ends share the room, so neither moves the wrong way.
    room = min(1., STRETCH*strength*span/max(down+up, 1e-6))
    bottom, top = lo-down*room, hi+up*room
    y = np.interp(x, (0, lo, hi, 1), (0, bottom, top, max(top, 1)))
    now = float(np.interp(mid, x, y))
    day = float(_ramp(mid, *NIGHT))
    want = max(mid, now)+strength*day*(.45*max(MIDDLE-mid, 0)+_LIFT*(1-float(_ramp(mid, .71, .82))))
    # A hump that is highest at the middle and starts flat, so black stays where it is.
    t = np.clip((x-lo)/span, 0, 1)
    peak = min(max((mid-lo)/span, .25), .75)
    rise, fall = (peak/(1-peak), 1.) if peak >= .5 else (1., (1-peak)/peak)
    hump = ((t/peak)**rise*((1-t)/(1-peak))**fall)**1.2
    return x, np.maximum.accumulate(np.clip(y+(want-now)*hump, 0, 1)).astype(np.float32)


def _local(light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope and offset of a self-guided filter (He et al. 2013): brightness without texture, edges kept."""
    side = 2*max(1, max(light.shape)//60)+1

    def mean(x):
        return cv.blur(x, (side, side), borderType=cv.BORDER_REFLECT_101)
    mu = mean(light)
    var = np.maximum(mean(light*light)-mu*mu, 0)
    a = var/(var+.0016)
    return mean(a), mean(mu-a*mu)


def _into_range(lab: np.ndarray) -> np.ndarray:
    """Linear RGB, with colours the screen cannot show made paler instead of shifted."""
    light = _light(lab)
    out = (light.max(axis=2) > 1.0005) | (light.min(axis=2) < -.0005)
    if out.any():
        p = lab[out][None]
        low, high = np.zeros(p.shape[1], np.float32), np.ones(p.shape[1], np.float32)
        for _ in range(7):
            half = (low+high)/2
            q = p.copy()
            q[..., 1:] *= half[:, None]
            tried = _light(q)[0]
            fits = (tried.max(axis=1) <= 1.0005) & (tried.min(axis=1) >= -.0005)
            low, high = np.where(fits, half, low), np.where(fits, high, half)
        p[..., 1:] *= low[:, None]
        light[out] = _light(p)[0]
    return np.clip(light, 0, 1)


def tone_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Fit light, contrast and colour of an 8-bit RGB photo; strength is 0-1, same pixel grid."""
    if not strength or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    h, w = rgb.shape[:2]
    small = _lab(cv.pyrDown(cv.pyrDown(rgb)))[..., 0]  # a quarter of the size, only to measure
    x, y = _curve(small, strength)
    steeper = np.maximum(np.gradient(y, x)-1, 0).astype(np.float32)  # what the curve adds to contrast
    slope, offset = _local(small)
    out = np.empty_like(rgb)
    for top in range(0, h, _STRIPE):
        step(top, h)  # a large photo takes seconds; Stop works here too
        lab = _lab(rgb[top:top+_STRIPE])
        light = lab[..., 0]
        # The same rows of the small maps, enlarged.
        place = np.float32([[.25, 0, 0], [0, .25, top/4]])
        a, b = (cv.warpAffine(m, place, (w, len(lab)), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                              borderMode=cv.BORDER_REPLICATE) for m in (slope, offset))
        lit = _ramp(light, .15, .40)  # grain and colour specks in dark places stay as they are
        new = np.interp(light, x, y).astype(np.float32)
        detail = light-(a*light+b)
        quiet = np.clip(detail, -_QUIET, _QUIET)*(1-_ramp(light, *_DARK))
        new += .35*strength*lit*(np.clip(detail, -.06, .06)-quiet)-np.interp(light, x, steeper).astype(np.float32)*quiet
        new = np.clip(new, 0, 1)
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
        skin = _ramp(hue, -35, -5)*(1-_ramp(hue, 75, 95))*_ramp(chroma, .006, .02)*(1-_ramp(chroma, .10, .15))
        # Pale colours gain more than strong ones, skin the least.
        gain = 1+.36*strength*lit*_ramp(chroma, .008, .05)*(1-.9*_ramp(chroma, .07, .17))*(1-.75*skin)
        # Brighter places need more colour to look equally colourful.
        gain *= np.clip((new+.02)/(light+.02), .7, 1.35)**(.75*(1-.6*skin))
        lab[..., 0] = new
        lab[..., 1:] *= gain[..., None]
        p = _into_range(lab)
        p = np.where(p <= .0031308, 12.92*p, 1.055*cv.pow(p, 1/2.4)-.055)
        out[top:top+_STRIPE] = np.rint(p*255).astype(np.uint8)
    step(h, h)
    return out
