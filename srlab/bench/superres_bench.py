"""Super-resolution benchmark: shrink a clean photo, enlarge it back, compare.

The clean photo is the high-resolution ground truth. Bicubic is always the
baseline row. PSNR/SSIM use luma and skip a small border, as is usual for SR.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.image.superres import SCALES, SR_METHODS, output_size, times

SR_DEGRADATIONS = ('sr_clean', 'sr_phone')
_SEED = 42
_BLUR, _NOISE, _JPEG = .8, 3., 75


def shrink(rgb: np.ndarray, scale: float, degradation: str) -> tuple[np.ndarray, list]:
    """Make the low-resolution input. PIL bicubic is antialiased when shrinking."""
    h, w = rgb.shape[:2]
    steps = []
    if degradation == 'sr_phone':
        rgb = cv.GaussianBlur(rgb, (0, 0), _BLUR*scale/2)
        steps.append({'type': 'gaussian_blur', 'sigma_px': _BLUR*scale/2})
    low = np.array(Image.fromarray(rgb).resize((round(w/scale), round(h/scale)), Image.Resampling.BICUBIC))
    steps.append({'type': 'downsample', 'scale': scale, 'kernel': 'bicubic'})
    if degradation == 'sr_phone':
        grain = np.random.default_rng(_SEED).normal(0, _NOISE, low.shape)
        low = np.clip(np.rint(low + grain), 0, 255).astype(np.uint8)
        ok, data = cv.imencode('.jpg', cv.cvtColor(low, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, _JPEG])
        if not ok:
            raise ValueError('Không thể tạo mẫu JPEG.')
        low = cv.cvtColor(cv.imdecode(data, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
        steps += [{'type': 'rgb_noise', 'sigma': _NOISE, 'seed': _SEED}, {'type': 'jpeg', 'quality': _JPEG}]
    return low, steps


def benchmark_sr(rgb: np.ndarray, methods: list[str], scale: float, strength: float, degradation: str,
                 run: Callable[[np.ndarray, float, str, float], np.ndarray]) -> dict:
    if not 1 < scale <= SCALES[-1] or degradation not in SR_DEGRADATIONS:
        raise ValueError('Cấu hình đo phóng ảnh không hợp lệ.')
    if not methods or any(m not in SR_METHODS for m in methods):
        raise ValueError('Chọn ít nhất một phương pháp phóng ảnh để đo.')
    # Cut the photo to what the small copy enlarges to, so both cover the same scene.
    # 1e-9: a side that divides exactly must not lose a pixel.
    h, w = output_size(*(int(n/scale+1e-9) for n in rgb.shape[:2]), scale)
    if min(h, w) < 16*scale:
        raise ValueError(f'Ảnh chuẩn cần ít nhất {math.ceil(16*scale)} px mỗi chiều để đo {times(scale)}.')
    ref = np.ascontiguousarray(rgb[:h, :w])
    low, steps = shrink(ref, scale, degradation)
    items = []
    for method in dict.fromkeys(('sr_bicubic', *methods)):
        t = time.perf_counter()
        out = run(low.copy(), scale, method, strength)
        ms = 1000*(time.perf_counter()-t)
        if out.shape != ref.shape or out.dtype != np.uint8:
            raise ValueError(f'{method}: sai kích thước đầu ra.')
        items.append({'method': method, 'ms': round(ms, 3), **_scores(ref, out, 8)})
    lh, lw = low.shape[:2]
    return {
        'items': items, 'degradation': degradation, 'scale': scale,
        'reference': {'width': w, 'height': h}, 'degraded': {'width': lw, 'height': lh},
        'protocol': {
            'synthetic': True, 'steps': steps, 'border_px': 8, 'known_kernel': False,
            'channel': "BT.601 full-range Y'",
            'note': 'Ảnh chuẩn được thu nhỏ rồi phóng lại. Bicubic là mốc so sánh.',
        },
    }
