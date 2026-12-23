"""×1 RGB Gaussian denoising using the official KAIR FFDNet weights.

The model sees packed 2×2 samples, never interpolated pixels. Only the matching
12-layer CNN runs through OpenCV DNN; packing/sigma/odd-size handling are here.
See models_ml/README.md for provenance and conversion.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from runtime import inference_threads, tiles


_MODEL = Path(__file__).resolve().parent / 'models_ml' / 'ffdnet_rgb_core.onnx'
_SHA = '87969ecbc26f43b11f06e98b0a4e4701d5bfbbdef9427044ff2cb6ea2662ea99'
_TILE = 320
# Twelve 3x3 convolutions at 2x2-packet granularity: 12 packets per side.
_HALO = 24


def _load_net():
    try:
        data = _MODEL.read_bytes()
    except OSError as exc:
        raise RuntimeError('Thiếu mô hình FFDNet. Hãy giải nén lại toàn bộ SR Lab.') from exc
    if hashlib.sha256(data).hexdigest() != _SHA:
        raise RuntimeError('Tệp FFDNet không khớp SHA-256. Hãy giải nén lại bản gốc.')
    # Pass bytes, not a system-dependent ANSI path on Windows. One network per
    # request keeps the mutable setInput/forward state isolated between jobs.
    net = cv.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    return net


def _tile_rgb(net, rgb: np.ndarray, sigma: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h % 2 or w % 2:
        rgb = cv.copyMakeBorder(rgb, 0, h % 2, 0, w % 2, cv.BORDER_REPLICATE)
    ph, pw = rgb.shape[0] // 2, rgb.shape[1] // 2
    packed = np.empty((1, 13, ph, pw), dtype=np.float32)
    # FFDNet PixelUnshuffle order: channel, row offset, column offset.
    planes = rgb.reshape(ph, 2, pw, 2, 3).transpose(4, 1, 3, 0, 2)
    packed[0, :12] = planes.reshape(12, ph, pw)
    packed[0, 12] = sigma
    packed *= np.float32(1.0 / 255.0)
    net.setInput(packed)
    out = net.forward()
    unpacked = out.reshape(3, 2, 2, ph, pw).transpose(3, 1, 4, 2, 0)
    clean = unpacked.reshape(2 * ph, 2 * pw, 3)[:h, :w]
    return np.rint(np.clip(clean * 255.0, 0, 255)).astype(np.uint8)


def _process(rgb: np.ndarray, sigma: float, tile: int) -> np.ndarray:
    if tile < 2 or tile % 2:
        raise ValueError('FFDNet tile size must be even and positive.')
    h, w = rgb.shape[:2]
    net = _load_net()
    out = np.empty_like(rgb)
    with inference_threads():
        for y, x in tiles(h, w, tile):
            # Even origins preserve the packet phase. Each core pixel has
            # exactly the same input context as in whole-frame inference.
            y0, x0 = max(0, y - _HALO), max(0, x - _HALO)
            y1, x1 = min(h, y + tile), min(w, x + tile)
            block = rgb[y0:y1 + _HALO, x0:x1 + _HALO]
            clean = _tile_rgb(net, block, sigma)
            out[y:y1, x:x1] = clean[y-y0:y1-y0, x-x0:x1-x0]
    return out


def ffdnet_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Denoise 8-bit RGB on the same grid, without mutating input.

    σ is a noise assumption in 8-bit levels, not a measured image property.
    The slider maps [0,1] to σ=0..30. A small near-zero blend avoids sudden
    model bias as the slider moves off zero.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
            rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError('FFDNet cần ảnh RGB 8-bit.')
    if not 0 <= strength <= 1:
        raise ValueError('Độ mạnh phải trong khoảng 0–100%.')
    if strength == 0 or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    sigma = 30.0 * float(strength)
    result = _process(rgb, sigma, _TILE)
    if sigma < 3.0:
        weight = sigma / 3.0
        result = cv.addWeighted(rgb, 1-weight, result, weight, 0.0)
    return result

