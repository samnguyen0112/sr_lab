"""True super resolution: ×2 / ×4 output with new pixels.

sr_ai uses every subpixel phase of Real-ESRGAN general-x4v3. sr_text starts from
the same blend, then corrects it until it shrinks back to the input, so letters
keep the strokes that were really there. Bicubic and Lanczos are interpolation
baselines: they add pixels but no new information.

The network exists in two official trainings: x4v3 removes noise strongly, wdn
keeps more of it, fine texture included. `denoise` mixes the weights of both.
Added AI detail is a plausible guess, not evidence of what was in the scene.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import BoundedSemaphore

import cv2 as cv
import numpy as np

from engine import Network, as_input
from runtime import inference_threads, step, tiles

SCALES = (2, 4)
SR_METHODS = ('sr_ai', 'sr_text', 'sr_lanczos', 'sr_bicubic')
MAX_OUTPUT_PIXELS = 40_000_000
MODEL = Path(__file__).resolve().parent / 'models_v4' / 'realesrgan-x4v3-phases.onnx'
MODEL_SHA256 = '8b0aeecc789485dfd3b1f41ab0534d867ff666c9dbb82b53e78a43e42233544f'
MILD_MODEL = MODEL.with_name('realesrgan-wdn-x4v3-phases.onnx')  # weak noise removal
MILD_SHA256 = '4640daf960d3a95c47548366541f75c4db33b11f71352bc0399b0bc477a6019e'
TILE = 320
HALO = 34  # 34 adjacent 3×3 convolutions: the exact receptive field.
_INTERPOLATION = {'sr_bicubic': cv.INTER_CUBIC, 'sr_lanczos': cv.INTER_LANCZOS4}
_GATE = BoundedSemaphore(1)
# Back-projection for sr_text, chosen on separate tuning pages (NGHIEN-CUU.md).
_ROUNDS = 6
_NOISE_LEVEL = 12.  # grey levels; smaller differences are mostly grain and JPEG
_REACH = 3*_ROUNDS  # one round looks at most 2 input pixels away; 3 is safe


def model_bytes(path: Path = MODEL, checksum: str = MODEL_SHA256) -> bytes:
    """A verified ×4 model file."""
    try:
        b = path.read_bytes()
    except OSError as exc:
        raise RuntimeError('Thiếu mô hình phóng ảnh. Hãy giải nén toàn bộ bản SR Lab.') from exc
    if hashlib.sha256(b).hexdigest() != checksum:
        raise RuntimeError('Mô hình phóng ảnh không khớp SHA-256. Hãy giải nén lại bản gốc.')
    return b


def load_network(denoise: float = 1.) -> Network:
    """The network with 48 outputs per pixel, its weights mixed for this denoise level."""
    if denoise == 1:
        return Network(model_bytes())
    mild = model_bytes(MILD_MODEL, MILD_SHA256)
    return Network(model_bytes(), other=mild, share=denoise) if denoise else Network(mild)


def interpolate(plane: np.ndarray, scale: int, method: str = 'sr_bicubic') -> np.ndarray:
    h, w = plane.shape[:2]
    return cv.resize(plane, (w*scale, h*scale), interpolation=_INTERPOLATION[method])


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


def _match_input(big: np.ndarray, rgb: np.ndarray, scale: int) -> np.ndarray:
    """Iterative back-projection (Irani & Peleg, 1991) with noise coring.

    Shrink the enlarged image, compare it with the input and add the difference
    back. The weight d²/(d²+T²) passes large differences (a wrong stroke) and
    holds back small ones, which would copy grain and JPEG marks into the result.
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
            for _ in range(_ROUNDS):
                miss = seen-cv.resize(guess, size, interpolation=cv.INTER_AREA)
                power = miss*miss
                miss *= power/(power+_NOISE_LEVEL**2)
                guess += cv.resize(miss, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
            core = guess[(y-y0)*scale:(ye-y0)*scale, (x-x0)*scale:(xe-x0)*scale]
            out[y*scale:ye*scale, x*scale:xe*scale] = np.clip(np.rint(core), 0, 255)
    return out


def check_size(h: int, w: int, scale: int) -> None:
    if h*w*scale*scale > MAX_OUTPUT_PIXELS:
        limit = MAX_OUTPUT_PIXELS / scale**2 / 1e6
        raise ValueError(f'Phóng ×{scale} chỉ nhận ảnh tối đa {limit:g} megapixel. Hãy cắt nhỏ ảnh hoặc chọn hệ số thấp hơn.')


def upscale_rgb(rgb: np.ndarray, scale: int, method: str = 'sr_ai', strength: float = 1.,
                denoise: float = 1.) -> np.ndarray:
    """Return uint8 RGB with scale× the width and height.

    strength is the share of AI in sr_ai and sr_text: 0 starts from plain
    bicubic without running the network, 1 from the full network. denoise only
    affects sr_ai: how strongly the network removes noise, 0 keeps the most grain
    and texture. sr_text always uses 1, which scored best on every text test.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError('Cần ảnh RGB 8-bit.')
    if scale not in SCALES:
        raise ValueError('Chỉ hỗ trợ phóng ×2 hoặc ×4.')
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
    if method == 'sr_text':
        denoise = 1.
    plain = strength == 0 or min(h, w) < 3
    out = interpolate(rgb, scale) if plain else _network(rgb, scale, float(strength), float(denoise))
    if method == 'sr_text':
        with inference_threads():
            out = _match_input(out, rgb, scale)
    return out
