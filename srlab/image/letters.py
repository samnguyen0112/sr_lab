"""Make blurred letters readable: text on screens, signs and paper, photographed from afar.

Out-of-focus light adds up before a phone brightens and compresses it, so letters
swell and the gaps between their strokes fill. Here the picture is first bent back
towards amounts of light. Then everything that is lighter than the ground the
letters stand on, and everything that is darker, is deblurred by itself
(Richardson-Lucy). Neither can pass below the ground, so no dark rings appear.

Nothing is read or guessed: strokes that merged completely stay merged. Faces and
textures lose their finest detail, so this is meant for text only.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import inference_threads, step

_GLOWING = 4.     # brightness to this power for light text: more than plain light (2.2), as phones also compress highlights
_PRINTED = 2.2    # the same for dark text
_ROUNDS = 30
_TILE = 1024
_MISFIT = .09     # a blur that explains the picture leaves less than this unexplained
_GLOW = .06       # light around letters that is not a stroke, as a share of the strongest one nearby
_RIM = .5         # rims of the opposite kind beside letters, likewise
_LEAST, _MOST = .09, .14  # limits of the blur, in letter heights
FAINTEST = .7     # and in pixels: small sharp print measures up to .45, whatever its height
BLURRED = .035   # blur in letter heights from which text needs this. Sharp pages measure .012-.020, see docs/NGHIEN-CUU.md
_TRIED = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7)


def _soft(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma, borderType=cv.BORDER_REFLECT_101)


def _smaller(x, by):
    h, w = x.shape[:2]
    return cv.resize(x, (max(1, round(w/by)), max(1, round(h/by))), interpolation=cv.INTER_AREA) if by > 1 else x


def _ground(gray, reach):
    """Brightness (0-1) behind the letters: the usual level nearby, then the mean of what is close to it."""
    by = max(1., reach/24)  # a coarse map is enough
    small = _smaller(gray, by)
    r = min(24, min(small.shape)-1)
    if r < 1:
        return gray.astype(np.float32)/255
    wide = cv.copyMakeBorder(small, r, r, r, r, cv.BORDER_REFLECT_101)
    level, seen = cv.medianBlur(wide, 2*r+1).astype(np.float32), wide.astype(np.float32)
    for near in (24, 12, 8):
        like = (np.abs(seen-level) < near).astype(np.float32)
        level = (_soft(like*seen, r/3)+1e-3*level)/(_soft(like, r/3)+1e-3)
    level = level[r:-r, r:-r]
    return cv.resize(level, gray.shape[::-1], interpolation=cv.INTER_LINEAR)/255


def _box(reach):
    return cv.getStructuringElement(cv.MORPH_RECT, (2*max(1, round(reach))+1,)*2)


def _split(gray, ground, near):
    """What is lighter and what is darker than the ground, in light, without grain, glow and the rims phones add."""
    step()
    v = gray.astype(np.float32)/255
    off = v-ground
    power = _GLOWING if np.maximum(off, 0).sum() > np.maximum(-off, 0).sum() else _PRINTED
    step()
    grain = 1.4826*float(np.median(np.abs(off[::3, ::3])))*power*ground**(power-1)
    base = ground**power
    step()
    off = v**power-base
    sides = [np.maximum(way*off, 0) for way in (1, -1)]
    strong = []
    for side in sides:
        step()
        strong.append(_soft(cv.dilate(side, _box(near)), max(1., near/2)))
    clean = []
    for side, own, other in zip(sides, strong, strong[::-1]):
        step()
        clean.append(np.maximum(side-np.maximum(np.maximum(_GLOW*own, _RIM*other), grain), 0)/(1-_GLOW)+1e-4)
    return base, clean, power


def _deblur(seen, sigma):
    x, size = seen.copy(), (2*int(np.ceil(3*sigma))+1,)*2
    for _ in range(_ROUNDS):
        would_show = cv.GaussianBlur(x, size, sigma, borderType=cv.BORDER_REFLECT_101)
        wrong = cv.divide(seen, cv.max(would_show, 1e-5))
        x = cv.multiply(x, cv.GaussianBlur(wrong, size, sigma, borderType=cv.BORDER_REFLECT_101))
    return x


def _filled(x, seen, sigma, rise):
    """Deblurring overshoots at edges and hollows wide strokes out.

    So nothing gets more than rise times as strong as the strongest ink nearby, and evenly strong strokes stay.
    """
    x = np.minimum(x, rise*cv.dilate(seen, _box(6*sigma)))
    return np.maximum(x, seen-6*(cv.dilate(seen, _box(1.5*sigma))-seen))


def is_text(gray):
    """Do most marks form rows of words on an even ground? Unlike is_document, this still works when the text is blurred.

    Returns the usual height of the rows in pixels, 0 when this is not text.
    """
    small = _smaller(gray, max(1., max(gray.shape)/1600))
    if min(small.shape) < 48:
        return 0.
    off = small.astype(np.float32)/255-_ground(small, 160*max(small.shape)/1600)
    if (np.abs(off) < .06).mean() < .45:
        return 0.
    limit = max(.12, .5*float(np.quantile(np.abs(off), .98)))
    for way in (1, -1):
        ink = cv.morphologyEx((way*off > limit).astype(np.uint8), cv.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        _, _, found, middle = cv.connectedComponentsWithStats(ink, connectivity=8)
        w, h, size = (found[1:, i].astype(float) for i in (cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
        word = (h >= 6) & (h < .12*small.shape[0]) & (w > .6*h) & (size > .25*w*h) & (size < .92*w*h)
        if not 3 <= word.sum() <= 3000:
            continue
        left, y = found[1:, cv.CC_STAT_LEFT][word].astype(float), middle[1:, 1][word]
        w, h = w[word], h[word]
        right, tall = left+w, np.maximum(h[:, None], h[None])
        gap = np.maximum(left[:, None], left[None])-np.minimum(right[:, None], right[None])
        beside = (np.abs(y[:, None]-y[None]) < .3*tall) & (tall < 1.7*np.minimum(h[:, None], h[None])) & (gap < 2*tall)
        np.fill_diagonal(beside, False)
        in_row = beside.any(1) | (w > 5*h)
        words = np.maximum(1, w/(3*h))[in_row].sum()  # strong blur joins a whole row
        if in_row.sum() >= 5 and words >= 20 and size[word][in_row].sum() >= .75*size.sum():
            return float(np.median(h[in_row])*max(gray.shape)/max(small.shape))
    return 0.


def needs_letters(gray):
    """Is this text too blurred to read comfortably?"""
    row = is_text(gray)
    if not row:
        return False
    blur, tall = measure(gray)
    return .5*row < tall < 2*row and blur >= max(FAINTEST, BLURRED*tall)


def letter_height(gray, ground=None):
    """Usual height in pixels of a word, 0 without words. Blurred letters touch, so words are what can be found."""
    by = max(1., max(gray.shape)/2000)
    small = _smaller(gray, by)
    ground = _ground(small, 160/by) if ground is None else _smaller(ground, by)
    off = small.astype(np.float32)/255-ground
    ink = np.abs(off) > max(.12, .5*float(np.quantile(np.abs(off), .98)))
    _, _, found, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    w, h, size = (found[1:, i].astype(float) for i in (cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
    word = (h >= 6) & (h < .25*small.shape[0]) & (w > .3*h) & (w < 25*h) & (size > .2*w*h) & (size < .95*w*h)
    if word.sum() < 5:
        return 0.
    order = np.argsort(h[word])
    share = np.cumsum(w[word][order])
    return float(h[word][order][np.searchsorted(share, share[-1]/2)]*by)


def _busiest(gray, ground, side):
    """The square with the most ink, to measure on."""
    h, w = gray.shape
    if max(h, w) <= side:
        return np.s_[:, :]
    ink = _smaller(np.abs(gray.astype(np.float32)/255-ground), 8)
    n = [min(side//8, m) for m in ink.shape]
    score = cv.boxFilter(ink, -1, (n[1], n[0]), anchor=(0, 0), borderType=cv.BORDER_CONSTANT)
    score = score[:ink.shape[0]-n[0]+1, :ink.shape[1]-n[1]+1]
    y, x = np.unravel_index(int(score.argmax()), score.shape)
    return np.s_[y*8:y*8+side, x*8:x*8+side]


def measure(gray):
    """Blur (sigma) that best fits the letters and their height, both in pixels; zeros without letters."""
    step()
    ground = _ground(gray, 160)
    step()
    tall = letter_height(gray, ground)
    if not tall:
        return 0., 0.
    step()
    unit = tall/45  # the blurs to try are for letters of about this height
    part = _busiest(gray, ground, int(900*max(1., unit)))
    by = max(1., 2*unit)
    small, level = _smaller(gray[part], by), _smaller(ground[part], by)
    _, sides, _ = _split(small, level, tall/by/2)
    power = sum(float((y**2).mean()) for y in sides)
    before, fits = 0., _TRIED[-1]
    for n, sigma in enumerate(_TRIED):
        step()
        s = sigma*unit/by
        miss = (sum(float(((_soft(_deblur(y, s), s)-y)**2).mean()) for y in sides)/power)**.5
        if miss > _MISFIT:  # sharpened by the phone, or simply less blurred than this
            fits = _TRIED[n-1]+(sigma-_TRIED[n-1])*(_MISFIT-before)/(miss-before) if n else sigma*_MISFIT/miss
            break
        before = miss
    return fits*unit, tall


def letters_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Sharpen blurred text on the same pixel grid. At .55 the measured blur is removed; more assumes a wider one."""
    h, w = rgb.shape[:2]
    if not strength or min(h, w) < 16:
        return rgb.copy()
    step(0, 1)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    blur, tall = measure(gray)
    # Phones sharpen, so blurred letters measure less than they are. Sharp ones do not need more than measured.
    # Their strokes also kept their full strength, while blurred ones faded.
    faded = max(0., 100*blur/tall-3) if tall else 1.
    least = _LEAST*min(1., faded)
    sigma = (min(max(blur, least*tall), _MOST*tall) if tall else 2.)*(.45+strength)
    ycc = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)
    # Only judging uses smaller copies. The photo itself is worked on pixel by pixel.
    step()
    calm = _soft(gray, .21*sigma)  # finer than the blur, so only grain
    step()
    ground = _ground(gray, max(24., 3.5*(tall or 45)))
    base, sides, power = _split(calm, ground, (tall or 45)/2)
    new = np.empty_like(base)
    halo = int(np.ceil(9*sigma))
    corners = [(y, x) for y in range(0, h, _TILE) for x in range(0, w, _TILE)]
    for n, (top, left) in enumerate(corners):
        step(n, len(corners))
        y, x = max(0, top-halo), max(0, left-halo)
        part = np.s_[y:top+_TILE+halo, x:left+_TILE+halo]
        with inference_threads():
            light, dark = (_filled(_deblur(side[part], sigma), side[part], sigma, 1+faded) if side[part].max() > 2e-4
                           else side[part] for side in sides)  # empty ground needs no work
        inner = np.s_[top-y:top-y+_TILE, left-x:left-x+_TILE]
        new[top:top+_TILE, left:left+_TILE] = (base[part]+light-dark)[inner]
    step(len(corners), len(corners))
    new = np.clip(new, 0, 1)**(1/power)*255
    step(len(corners), len(corners))
    share = min(1., 4*strength)
    ycc[..., 0] = np.clip(np.rint(gray+share*(new-gray)), 0, 255)
    for i in (1, 2):  # phones leave colour specks on thin strokes
        step(len(corners), len(corners))
        ycc[..., i] = cv.addWeighted(cv.GaussianBlur(ycc[..., i], (0, 0), sigma), share, ycc[..., i], 1-share, 0)
    return cv.cvtColor(ycc, cv.COLOR_YCrCb2RGB)
