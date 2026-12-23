"""True super resolution: ×2 / ×4 output with new pixels.

sr_ai uses every subpixel phase of Real-ESRGAN general-x4v3. Bicubic and
Lanczos are interpolation baselines: they add pixels but no new information.
Added AI detail is a plausible guess, not evidence of what was in the scene.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import BoundedSemaphore

import cv2 as cv
import numpy as np

from runtime import inference_threads, tiles

SCALES = (2, 4)
SR_METHODS = ('sr_ai', 'sr_lanczos', 'sr_bicubic')
MAX_OUTPUT_PIXELS = 40_000_000
MODEL = Path(__file__).resolve().parent / 'models_v4' / 'realesrgan-x4v3-phases.onnx'
MODEL_SHA256 = '8b0aeecc789485dfd3b1f41ab0534d867ff666c9dbb82b53e78a43e42233544f'
TILE = 320
HALO = 34  # 34 adjacent 3×3 convolutions: the exact receptive field.
_INTERPOLATION = {'sr_bicubic': cv.INTER_CUBIC, 'sr_lanczos': cv.INTER_LANCZOS4}
_GATE = BoundedSemaphore(1)


def model_bytes() -> bytes:
    """The verified ×4 model file."""
    try:
        b = MODEL.read_bytes()
    except OSError as exc:
        raise RuntimeError('Thiếu mô hình phóng ảnh. Hãy giải nén toàn bộ bản SR Lab.') from exc
    if hashlib.sha256(b).hexdigest() != MODEL_SHA256:
        raise RuntimeError('Mô hình phóng ảnh không khớp SHA-256. Hãy giải nén lại bản gốc.')
    return b


def _load():
    net = cv.dnn.readNetFromONNX(np.frombuffer(model_bytes(), dtype=np.uint8))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    return net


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


def _network(rgb: np.ndarray, scale: int, strength: float, tile: int = TILE) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = interpolate(rgb, scale)
    pad = cv.copyMakeBorder(rgb, HALO, HALO, HALO, HALO, cv.BORDER_REFLECT_101)
    with _GATE, inference_threads():
        net = _load()
        for y, x in tiles(h, w, tile):
            ye, xe = min(h, y+tile), min(w, x+tile)
            block = pad[y:ye+2*HALO, x:xe+2*HALO]
            net.setInput(cv.dnn.blobFromImage(block, 1/255., swapRB=False))
            core = net.forward()[0][:, HALO:HALO+ye-y, HALO:HALO+xe-x]
            base = rgb[y:ye, x:xe].repeat(scale, 0).repeat(scale, 1).astype(np.float32)
            sharp = np.clip(base + 255.*_arrange(core, scale), 0, 255)
            area = np.s_[y*scale:ye*scale, x*scale:xe*scale]
            soft = out[area].astype(np.float32)
            out[area] = np.rint(soft + strength*(sharp-soft)).astype(np.uint8)
    return out


def upscale_rgb(rgb: np.ndarray, scale: int, method: str = 'sr_ai', strength: float = 1.) -> np.ndarray:
    """Return uint8 RGB with scale× the width and height.

    strength only affects sr_ai: 0 is plain bicubic, 1 is the full network.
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
    h, w = rgb.shape[:2]
    if h*w*scale*scale > MAX_OUTPUT_PIXELS:
        limit = MAX_OUTPUT_PIXELS / scale**2 / 1e6
        raise ValueError(f'Phóng ×{scale} chỉ nhận ảnh tối đa {limit:g} megapixel. Hãy cắt nhỏ ảnh hoặc chọn hệ số thấp hơn.')
    if method != 'sr_ai':
        return interpolate(rgb, scale, method)
    if strength == 0 or min(h, w) < 3:
        return interpolate(rgb, scale)
    return _network(rgb, scale, float(strength))
