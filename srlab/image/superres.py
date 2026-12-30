"""True super resolution: ×1.5 to ×4 output with new pixels.

sr_ai uses every subpixel phase of Real-ESRGAN general-x4v3, then corrects the
result until it shrinks back to the input, except for what looks like grain or
JPEG marks. sr_text does the same with a rule made for letters, which lets more
grain through. Bicubic and Lanczos are interpolation baselines: they add pixels
but no new information.

The network only makes ×2 and ×4. Any other size is made one step larger, then
shrunk to the exact number of pixels.

The network exists in two official trainings: x4v3 removes noise strongly, wdn
keeps more of it, fine texture included. `denoise` mixes the weights of both.
Added AI detail is a plausible guess, not evidence of what was in the scene.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from threading import BoundedSemaphore

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core.engine import ModelError, Network, as_input
from srlab.core.paths import MODELS
from srlab.core.runtime import aside, inference_threads, step, tiles
from srlab.image.recommendations import GRAIN_BANDS, blockiness

SCALES = (2, 4)  # what the network makes itself; video uses only these
PHOTO_SCALES = (1.5, 2, 3, 4)
SCREEN = 3840  # long side of a 4K photo
SR_METHODS = ('sr_ai', 'sr_text', 'sr_lanczos', 'sr_bicubic')
MAX_OUTPUT_PIXELS = 40_000_000
MODEL = MODELS / 'realesrgan-x4v3-phases.onnx'
MODEL_SHA256 = '8b0aeecc789485dfd3b1f41ab0534d867ff666c9dbb82b53e78a43e42233544f'
MILD_MODEL = MODEL.with_name('realesrgan-wdn-x4v3-phases.onnx')  # weak noise removal
MILD_SHA256 = '4640daf960d3a95c47548366541f75c4db33b11f71352bc0399b0bc477a6019e'
TILE = 320
HALO = 34  # 34 adjacent 3×3 convolutions: the exact receptive field.
_INTERPOLATION = {'sr_bicubic': cv.INTER_CUBIC, 'sr_lanczos': cv.INTER_LANCZOS4}
_GATE = BoundedSemaphore(1)
# Back-projection, chosen on separate tuning pages and photos (docs/NGHIEN-CUU.md).
_ROUNDS = 6        # sr_text
_PHOTO_ROUNDS = 2  # sr_ai; more changed nothing
_SOFTNESS = .4     # blur of a typical photo, in input pixels
_NOISE_LEVEL = 12.  # sr_text, grey levels; smaller differences are mostly grain and JPEG
_CALMEST = 10       # sr_ai: percent of each brightness that shows how large its grain is
_MARGIN = 1.2       # and how far above that grain a difference has to be
# Grey levels per percent of blockiness (how common visible 8 px jumps are). The two units
# differ, so this is a measured match: less brought JPEG marks back, more gained nothing.
_BLOCK_LEVELS = 1.
# Share of the fine texture that the network left in those places. It kept .47-.80 of
# grain, but .84-.97 of real detail such as fields of small lights.
_KEPT = .83
# Real grain shows at nearly every brightness. LED walls in small, soft photos can pass
# the test above at one or two of them, and cleaning those wiped the lights out.
_GRAIN_SHARE = .65
# Grain is as often lighter as darker than its surroundings (skewness about 0), while
# lights are bright dots: .35 to .74 in LED photos, even after heavy compression.
_LOPSIDED = .30
# Cleaning strengths tried on a photo with clear grain. While it is grain that goes, each
# step removes a lot; then the curve flattens and more only wears down skin and wood.
_FLAT = .4      # of the steepest step: from there on it stops
_WORTH = 2.1    # weaker grain is left alone; clean and lightly grained photos measured up to 1.96
_STRONGEST = .8
_LEFT = .3      # no flat part found, and more than this of the texture left: it is fur or
_CAREFUL = .4   # cloth, so clean carefully: this much, or a twelfth of the level if that is more
_DIAGONAL = np.float32([[.5, -.5], [-.5, .5]])
# One round looks at most 2 input pixels away, plus 3 for the averages on photos.
_REACH = max(3*_ROUNDS, 5*_PHOTO_ROUNDS)
_MEAN = np.full((1, 3), 1/3, np.float32)  # of the three colours


def model_bytes(path: Path = MODEL, checksum: str = MODEL_SHA256) -> bytes:
    """A verified ×4 model file."""
    try:
        b = path.read_bytes()
    except OSError as exc:
        raise ModelError('Thiếu mô hình phóng ảnh. Hãy giải nén toàn bộ bản SR Lab.') from exc
    if hashlib.sha256(b).hexdigest() != checksum:
        raise ModelError('Mô hình phóng ảnh không khớp SHA-256. Hãy giải nén lại bản gốc.')
    return b


def load_network(denoise: float = 1., fast: bool = False) -> Network:
    """The network with 48 outputs per pixel, its weights mixed for this denoise level."""
    if denoise == 1:
        return Network(model_bytes(), fast=fast)
    mild = model_bytes(MILD_MODEL, MILD_SHA256)
    return Network(model_bytes(), fast=fast, other=mild, share=denoise) if denoise else Network(mild, fast=fast)


def output_size(h: int, w: int, scale: float) -> tuple[int, int]:
    """Height and width after enlarging. web/main.js rounds the same way."""
    return int(h*scale+.5), int(w*scale+.5)


def screen_scale(h: int, w: int) -> float:
    """The scale that brings the long side to 4K."""
    side = max(h, w)
    if side >= SCREEN:
        raise ValueError(f'Ảnh đã đủ cỡ 4K: cạnh dài {side} px, đích là {SCREEN} px. Muốn lớn hơn, hãy chọn một hệ số phóng.')
    if side*SCALES[-1] < SCREEN:
        raise ValueError('Ảnh quá nhỏ để lên 4K: phóng ×4 vẫn chưa đủ. Hãy chọn ×4.')
    return SCREEN/side


def times(scale: float) -> str:
    return f'×{scale:.3g}'.replace('.', ',')


def interpolate(plane: np.ndarray, scale: float, method: str = 'sr_bicubic') -> np.ndarray:
    return cv.resize(plane, output_size(*plane.shape[:2], scale)[::-1], interpolation=_INTERPOLATION[method])


def _arrange(phases: np.ndarray, scale: int) -> np.ndarray:
    """PixelShuffle (48,h,w) → (4h,4w,3); ×2 averages each 2×2 block of the ×4 grid."""
    h, w = phases.shape[1:]
    p = phases.reshape(3, 4, 4, h, w)
    if scale == 2:
        p = p.reshape(3, 2, 2, 2, 2, h, w).mean(axis=(2, 4))
    return p.transpose(3, 1, 4, 2, 0).reshape(h*scale, w*scale, 3)


def blend(rgb: np.ndarray, phases: np.ndarray, scale: int, strength: float, soft: np.ndarray) -> np.ndarray:
    """bicubic + strength × (AI − bicubic) as uint8; `soft` is the bicubic image."""
    h, w = rgb.shape[:2]
    base = cv.resize(rgb, (w*scale, h*scale), interpolation=cv.INTER_NEAREST).astype(np.float32)
    sharp = np.clip(cv.scaleAdd(_arrange(phases, scale).astype(np.float32), 255., base), 0, 255)
    return cv.convertScaleAbs(cv.addWeighted(sharp, strength, soft.astype(np.float32), 1-strength, 0))


def _network(rgb: np.ndarray, scale: int, strength: float, denoise: float = 1., tile: int = TILE) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = interpolate(rgb, scale)
    # Reflect past the edge up to a whole tile, so the network sees one input size.
    pad = cv.copyMakeBorder(rgb, HALO, HALO + -h % tile, HALO, HALO + -w % tile, cv.BORDER_REFLECT_101)
    with _GATE, inference_threads():
        net = load_network(denoise)
        for y, x in tiles(h, w, tile):
            ye, xe = min(h, y+tile), min(w, x+tile)
            block = pad[y:y+tile+2*HALO, x:x+tile+2*HALO]
            phases = net(as_input(block))[0][:, HALO:HALO+ye-y, HALO:HALO+xe-x]
            area = np.s_[y*scale:ye*scale, x*scale:xe*scale]
            out[area] = blend(rgb[y:ye, x:xe], phases, scale, strength, out[area])
    return out


def _power(miss: np.ndarray) -> np.ndarray:
    """Mean square of a difference around each pixel."""
    return cv.GaussianBlur(cv.transform(miss*miss, _MEAN), (5, 5), 1)


def _shrunk(big: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The enlarged photo at input size, as a slightly soft camera would have seen it.

    Without the softness, matching would also undo the sharpening of the network.
    """
    return cv.GaussianBlur(cv.resize(big, size, interpolation=cv.INTER_AREA), (3, 3), _SOFTNESS)


def around(plane: np.ndarray) -> np.ndarray:
    """Average around every 8th pixel of one tile."""
    mean = np.maximum(cv.blur(plane, (9, 9)), 0)  # rounding can leave -0.0001 in blank areas
    return mean[min(4, len(mean)//2)::8, min(4, mean.shape[1]//2)::8].ravel()


def _spots(big: np.ndarray, rgb: np.ndarray, scale: int) -> np.ndarray:
    """What the network did around every 8th pixel, as five rows.

    Power of its change, brightness, texture before and after, and the part of
    the change that alternates from pixel to pixel.
    """
    def texture(a):
        return around(_power(a-cv.GaussianBlur(a, (0, 0), 1)))
    h, w = rgb.shape[:2]
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    found = []
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            seen = rgb[y:y+TILE, x:x+TILE].astype(np.float32)
            part = big[y*scale:(y+TILE)*scale, x*scale:(x+TILE)*scale].astype(np.float32)
            guess = _shrunk(part, seen.shape[1::-1])
            level = gray[y:y+TILE, x:x+TILE].astype(np.float32)
            change = seen-guess
            fine = cv.filter2D(change, -1, _DIAGONAL)
            found.append(np.stack([around(_power(change)), around(level), texture(seen), texture(guess), around(_power(fine))]))
    return np.concatenate(found, axis=1)


def _grain(spots: np.ndarray) -> tuple[float, float, float]:
    """Typical power of the grain, share of the photo that shows it, and its fineness.

    What the network changed in the calmest places is the grain it removed.
    Black areas often have none while skin and sky are full of it, so every
    brightness is measured apart and the typical one counts. Where the network
    kept the texture it is detail, not grain, and does not count.
    """
    change, light, before, after, fine = spots
    grain, seen = [], 0
    for lo, hi in zip(GRAIN_BANDS, GRAIN_BANDS[1:]):
        band = (light > lo) & (light <= hi)
        size = int(band.sum())
        if size < max(12, .03*band.size):
            continue
        seen += size
        calm = band & (change <= np.percentile(change[band], 2*_CALMEST))
        if after[calm].sum() < _KEPT**2*before[calm].sum():
            grain.append((float(np.percentile(change[band], _CALMEST)), size,
                          math.sqrt(fine[calm].sum()/max(change[calm].sum(), 1e-6))))
    if not grain:
        return 0., 0., 1.
    power, _, fineness = sorted(grain)[len(grain)//2]
    return power, sum(size for _, size, _ in grain)/seen, fineness


def _noise_floor(big: np.ndarray, rgb: np.ndarray, scale: int) -> float:
    """How large a difference grain and JPEG marks alone make in this photo, in grey levels.

    JPEG marks sit around edges, not in calm places, so they are added.
    """
    spots = _spots(big, rgb, scale)
    typical = max(_grain(spots)[0], np.percentile(spots[0], _CALMEST))
    return _MARGIN*math.sqrt(typical)+_BLOCK_LEVELS*blockiness(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))


def _skewness(rgb: np.ndarray) -> np.ndarray:
    """Around every 8th pixel that is not black: above 0 for bright dots, below 0 for dark ones."""
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    fine = gray-cv.GaussianBlur(gray, (0, 0), 1.5)
    level, square, cube = (cv.blur(a, (9, 9))[4::8, 4::8].ravel() for a in (gray, fine*fine, fine**3))
    return (cube/np.maximum(square, 1e-3)**1.5)[level > GRAIN_BANDS[0]]


def _squares(rgb: np.ndarray) -> list[np.ndarray]:
    """The parts of a photo that its grain is judged by: all of a small one, four of a large one."""
    h, w = rgb.shape[:2]
    if max(h, w) <= 2*TILE:
        return [rgb]
    ys, xs = (sorted({min(max(0, n*q//4-TILE//2), max(0, n-TILE)) for q in (1, 3)}) for n in (h, w))
    return [np.ascontiguousarray(rgb[y:y+TILE, x:x+TILE]) for y in ys for x in xs]


def _judge(squares: list[np.ndarray]) -> tuple[float, float, np.ndarray]:
    """Strength and fineness of the grain (see grain), and the _spots they come from."""
    spots = np.concatenate([_spots(_network(a, 2, .55), a, 2) for a in squares], axis=1)
    power, share, fineness = _grain(spots)
    if share < _GRAIN_SHARE:
        return 0., 1., spots
    dots = np.concatenate([_skewness(a) for a in squares])
    if not dots.size or np.median(dots) > _LOPSIDED:  # tiny or black photos have no place to judge
        return 0., 1., spots
    return math.sqrt(power), fineness, spots


def grain(rgb: np.ndarray) -> tuple[float, float]:
    """Strength of a photo's grain in grey levels, and its fineness: 1 for single pixels, .5 for clumps.

    The network is the best judge of what is grain: it removes that and keeps
    texture. Strength 0 means no grain; a field of small lights can look like
    some, but only at a few brightnesses or with dots that are all brighter
    than their surroundings.
    """
    with aside():
        return _judge(_squares(rgb))[:2]


def _roughness(squares: list[np.ndarray], spots: np.ndarray) -> float:
    """Typical size of the fine and slightly coarser texture in those _spots, in grey levels."""
    found = []
    for a in squares:
        gray = cv.cvtColor(a, cv.COLOR_RGB2GRAY).astype(np.float32)
        texture = (gray-cv.GaussianBlur(gray, (0, 0), 2))**2
        found += [around(texture[y:y+TILE, x:x+TILE]) for y in range(0, len(gray), TILE) for x in range(0, gray.shape[1], TILE)]
    return float(np.sqrt(np.concatenate(found)[spots]).mean())


def flat_from(rough, share: float, most: float) -> tuple[float | None, float]:
    """Try strengths up to most: where more cleaning stops removing much, and what is left there.

    rough(k) is the texture left at strength k. It is flat where a step removes
    less than share of the steepest step so far; None if that never happens.
    """
    start = left = max(rough(0.), 1e-6)
    steepest = last = 0.
    for k in range(1, 10):
        if k/10 > most+.1:
            break
        now = rough(k/10)
        gone = max(left-now, 0.)
        steepest = max(steepest, gone)
        if gone < share*steepest:
            # Between the middles of the last two steps.
            return min(most, k/10-.15+.1*(last-share*steepest)/(last-gone)), now/start
        left, last = now, gone
    return None, left/start


def grain_strength(rgb: np.ndarray) -> tuple[float, float]:
    """FFDNet strength that takes a photo's grain away, 0 without clear grain, and the grain's level.

    How strong it has to be depends on the size of the grain as much as on its
    level, so the strengths are tried where the network found grain. The one at
    which more cleaning stops removing much is right. See docs/NGHIEN-CUU.md.
    """
    from srlab.image.ffdnet import ffdnet_rgb
    with aside():
        squares = _squares(rgb)
        level, fineness, (_, light, before, after, _) = _judge(squares)
        grainy = (light > GRAIN_BANDS[0]) & (light < GRAIN_BANDS[-1]) & (after < .5*before)
        if level < _WORTH or not grainy.any():
            return 0., level
        # Texture can keep the curve steep. Grain of this level and size never needed more.
        most = min(level*(.12+.30*max(.9-fineness, 0)), _STRONGEST)
        found, left = flat_from(lambda k: _roughness([ffdnet_rgb(a, k) for a in squares], grainy), _FLAT, most)
        if found is None:
            found = most if left < _LEFT else min(most, max(_CAREFUL, level/12))
        return found, level


def _match_input(big: np.ndarray, rgb: np.ndarray, scale: int, noise: float | None = None) -> np.ndarray:
    """Iterative back-projection (Irani & Peleg, 1991) that holds noise back.

    Shrink the enlarged image, compare it with the input and add the difference
    back, weighted so that grain and JPEG marks are not copied into the result.
    For letters the weight is d²/(d²+T²) at each pixel: a wrong stroke is a large
    difference. For photos, given the size of their noise, it is a Wiener filter:
    the share of the difference around each pixel that noise does not explain.
    """
    h, w = rgb.shape[:2]
    out = np.empty_like(big)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            step()  # Stop works here too
            y0, x0 = max(0, y-_REACH), max(0, x-_REACH)
            ye, xe = min(h, y+TILE), min(w, x+TILE)
            seen = rgb[y0:ye+_REACH, x0:xe+_REACH].astype(np.float32)
            size = seen.shape[1::-1]
            guess = big[y0*scale:(ye+_REACH)*scale, x0*scale:(xe+_REACH)*scale].astype(np.float32)
            for _ in range(_ROUNDS if noise is None else _PHOTO_ROUNDS):
                if noise is None:
                    miss = seen-cv.resize(guess, size, interpolation=cv.INTER_AREA)
                    power = miss*miss
                    miss *= power/(power+_NOISE_LEVEL**2)
                else:
                    miss = seen-_shrunk(guess, size)
                    power = _power(miss)
                    miss *= (np.maximum(power-noise**2, 0)/np.maximum(power, 1e-3))[..., None]
                guess += cv.resize(miss, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
            core = guess[(y-y0)*scale:(ye-y0)*scale, (x-x0)*scale:(xe-x0)*scale]
            out[y*scale:ye*scale, x*scale:xe*scale] = np.clip(np.rint(core), 0, 255)
    return out


def check_size(h: int, w: int, scale: float) -> None:
    if math.prod(output_size(h, w, scale)) > MAX_OUTPUT_PIXELS:
        limit = f'{math.floor(MAX_OUTPUT_PIXELS/scale**2/1e5)/10:g}'.replace('.', ',')
        raise ValueError(f'Phóng {times(scale)} chỉ nhận ảnh tối đa {limit} megapixel. Hãy cắt nhỏ ảnh hoặc chọn hệ số thấp hơn.')


def upscale_rgb(rgb: np.ndarray, scale: float, method: str = 'sr_ai', strength: float = 1.,
                denoise: float = 1.) -> np.ndarray:
    """Return uint8 RGB with scale× the width and height, for any scale above 1 up to 4.

    strength is the share of AI in sr_ai and sr_text: 1 starts from the full
    network, 0 needs no network and makes sr_ai plain bicubic. denoise only
    affects sr_ai: how strongly the network removes noise, 0 keeps the most grain
    and texture. sr_text always uses 1, which scored best on every text test.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError('Cần ảnh RGB 8-bit.')
    if not 1 < scale <= SCALES[-1]:
        raise ValueError('Hệ số phóng phải lớn hơn 1 và không quá 4.')
    if method not in SR_METHODS:
        raise ValueError('Phương pháp phóng ảnh không hợp lệ.')
    if not 0 <= strength <= 1:
        raise ValueError('Độ mạnh phải trong khoảng 0–100%.')
    if not 0 <= denoise <= 1:
        raise ValueError('Mức khử nhiễu phải trong khoảng 0–100%.')
    h, w = rgb.shape[:2]
    check_size(h, w, scale)
    if method in _INTERPOLATION:
        return interpolate(rgb, scale, method)
    text = method == 'sr_text'
    plain = strength == 0 or min(h, w) < 3
    if plain and not text:
        return interpolate(rgb, scale)
    grid = next(s for s in SCALES if s >= scale)
    out = interpolate(rgb, grid) if plain else _network(rgb, grid, float(strength), 1. if text else float(denoise))
    with inference_threads():
        out = _match_input(out, rgb, grid, None if text else _noise_floor(out, rgb, grid))
    if scale != grid:
        # Lanczos keeps pen strokes and fine texture sharper than plain averaging.
        size = output_size(h, w, scale)[::-1]
        out = np.array(Image.fromarray(out).resize(size, Image.Resampling.LANCZOS))
    return out
