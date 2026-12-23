"""Native-grid learned restoration from Real-ESRGAN general-x4v3.

The last trained convolution is fused across its 16 subpixel phases, so the
model emits a 3-channel residual per original pixel. The graph never produces
a high-resolution tensor and never sends photos or telemetry online.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import BoundedSemaphore

import cv2 as cv
import numpy as np

from runtime import inference_threads, tiles

MODEL = Path(__file__).resolve().parent / 'models_v4' / 'realesrgan-x4v3-native.onnx'
MODEL_SHA256 = 'badf859daf640da8629da02827742a95b05f2002dd0238cba1edf65ca4474ed3'
TILE = 320
HALO = 34  # 34 adjacent 3×3 stride-1 convolutions.
_GATE = BoundedSemaphore(1)


def _load():
    try:
        b = MODEL.read_bytes()
    except OSError as exc:
        raise RuntimeError('Thiếu mô hình AI. Hãy giải nén toàn bộ bản SR Lab.') from exc
    if hashlib.sha256(b).hexdigest() != MODEL_SHA256:
        raise RuntimeError('Mô hình AI không khớp SHA-256. Hãy giải nén lại bản gốc.')
    net = cv.dnn.readNetFromONNX(np.frombuffer(b, dtype=np.uint8))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    return net


def _float_inference(net, block):
    blob = cv.dnn.blobFromImage(block, 1.0 / 255.0, swapRB=False)
    net.setInput(blob)
    return net.forward()[0].transpose(1, 2, 0)


def _fused_tiles(rgb: np.ndarray, strength: float, tile: int = TILE) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb)
    # Reflection padding avoids black-padding artifacts. At tile boundaries
    # trimming the exact receptive field keeps the same full-frame context.
    pad = cv.copyMakeBorder(rgb, HALO, HALO, HALO, HALO, cv.BORDER_REFLECT_101)
    with _GATE, inference_threads():
        net = _load()
        for y, x in tiles(h, w, tile):
            end_y, end_x = min(h,y+tile), min(w,x+tile)
            core_h, core_w = end_y-y, end_x-x
            y1, x1 = end_y+2*HALO, end_x+2*HALO
            part = _float_inference(net,pad[y:y1,x:x1])
            clean = part[HALO:HALO+core_h,HALO:HALO+core_w]
            base = rgb[y:end_y,x:end_x].astype(np.float32)
            # Constrain invented corrections and chroma shifts. This still
            # permits >25 levels of texture/noise restoration at full gain.
            d = np.clip(clean*255.0-base,-(22+12*strength),22+12*strength)
            lum = cv.cvtColor(d,cv.COLOR_RGB2GRAY)[...,None]
            d = lum + np.clip(d-lum,-18.0,18.0)
            out[y:end_y,x:end_x] = np.rint(np.clip(base+strength*d,0,255)).astype(np.uint8)
    return out


def learned_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Restore uint8 RGB, shape preserved, strength 0 returns identical RGB."""
    if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or
            rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<1):
        raise ValueError('Cần ảnh RGB 8-bit.')
    if not 0 <= strength <= 1:
        raise ValueError('Độ mạnh phải trong khoảng 0–100%.')
    if strength == 0 or min(rgb.shape[:2])<3:
        return rgb.copy()
    # Flat color fields are already clean and have no recoverable structures.
    if np.all(rgb == rgb[0,0]):
        return rgb.copy()
    return _fused_tiles(rgb,float(strength))

