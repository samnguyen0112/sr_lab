"""Video benchmark and the built-in sample clip.

A clean clip is shrunk, given noise and real H.264 compression, enlarged back
and compared with the original. Besides PSNR/SSIM per frame it reports flicker:
how much the error of a frame changes after following the motion to the next
one. A steady error is hard to notice; one that jumps is seen as shimmering.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2 as cv
import numpy as np

from benchmark import _scores
from runtime import step
from video_io import Clip, probe, read_frames, write_video
from video_sr import VIDEO_METHODS, upscale_clip

FRAMES = 24
MAX_REFERENCE = 960*540
_SEED, _BLUR, _NOISE, _CRF, _BORDER = 42, .8, 3., 26, 8


def shrink_clip(frames: list[np.ndarray], scale: int, fps, folder: Path) -> list[np.ndarray]:
    """Low-resolution phone-like version of clean frames."""
    h, w = frames[0].shape[:2]
    grain = np.random.default_rng(_SEED)
    path = folder/'degraded.mp4'
    with write_video(path, w//scale, h//scale, fps, crf=_CRF) as write:
        for frame in frames:
            low = cv.resize(cv.GaussianBlur(frame, (0, 0), _BLUR*scale/2), (w//scale, h//scale),
                            interpolation=cv.INTER_AREA)
            write(np.uint8(np.clip(np.rint(low+grain.normal(0, _NOISE, low.shape)), 0, 255)))
    clip = probe(path)
    out = list(read_frames(clip, 0, len(frames)/float(clip.fps)))
    path.unlink()
    return out


def _luma(rgb: np.ndarray) -> np.ndarray:
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)


def flicker(reference: list[np.ndarray], output: list[np.ndarray]) -> float:
    """Mean change of the error along the true motion, in grey levels."""
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = reference[0].shape[:2]
    grid = np.dstack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
    clean = [_luma(f) for f in reference]
    error = [_luma(o).astype(np.float32)-c for o, c in zip(output, clean)]
    inner = np.s_[_BORDER:-_BORDER, _BORDER:-_BORDER]
    changes = []
    for t in range(1, len(clean)):
        back = dis.calc(clean[t], clean[t-1], None)
        previous = cv.remap(error[t-1], grid+back, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        changes.append(np.abs(error[t]-previous)[inner].mean())
    return float(np.mean(changes))


def benchmark_video(clip: Clip, start: float, scale: int, strength: float, folder: Path) -> dict:
    length = min(FRAMES/float(clip.fps), clip.duration-start)
    h, w = clip.height, clip.width
    k = min(1., (MAX_REFERENCE/(w*h))**.5)  # crop, never resize, the reference
    h, w = (int(n*k)//(2*scale)*(2*scale) for n in (h, w))
    if min(h, w) < 40*scale:
        raise ValueError(f'Video chuẩn cần ít nhất {40*scale} px mỗi chiều để đo ×{scale}.')
    y, x = (clip.height-h)//2, (clip.width-w)//2
    reference = [np.ascontiguousarray(f[y:y+h, x:x+w]) for f in read_frames(clip, start, length)]
    if len(reference) < 5:
        raise ValueError('Cần ít nhất 5 khung hình để đo. Hãy chọn điểm bắt đầu sớm hơn.')
    low = shrink_clip(reference, scale, clip.fps, folder)
    reference = reference[:len(low)]
    result: dict[str, list] = {m: [] for m in reversed(VIDEO_METHODS)}

    def counted():
        for n, frame in enumerate(low):
            step(n, len(low))
            yield frame

    t = time.perf_counter()
    for method, frame in upscale_clip(counted(), scale, VIDEO_METHODS, strength):
        result[method].append(frame)
    seconds = time.perf_counter()-t
    items = []
    for method, frames in result.items():
        step(len(low), len(low))
        rows = [_scores(a, b, _BORDER) for a, b in zip(reference, frames)]
        items.append({'method': method, 'flicker': round(flicker(reference, frames), 3),
                      **{key: float(np.mean([r[key] for r in rows])) if all(r[key] is not None for r in rows) else None
                         for key in ('psnr', 'ssim')}})
    return {'items': items, 'scale': scale, 'strength': strength, 'frames': len(low), 'seconds': round(seconds, 2),
            'reference': {'width': w, 'height': h},
            'degraded': {'width': w//scale, 'height': h//scale},
            'protocol': {'synthetic': True, 'blur_sigma': _BLUR*scale/2, 'noise_sigma': _NOISE, 'seed': _SEED,
                         'h264_crf': _CRF, 'border_px': _BORDER, 'channel': "BT.601 full-range Y'"}}


def make_sample(photo: Path, folder: Path) -> tuple[Path, Path]:
    """Hand-held pan over the NASA photo: (small noisy clip, clean ×2 reference)."""
    image = cv.cvtColor(cv.imdecode(np.fromfile(photo, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    w, h, n, fps = 448, 336, 96, 24
    t = np.linspace(0, 1, n)
    shake = np.random.default_rng(7).normal(0, 1, (3, n+8))
    shake = np.stack([np.convolve(s, np.ones(9)/9, 'valid') for s in shake])
    frames = []
    for i in range(n):
        zoom = 1+.10*np.sin(np.pi*t[i])
        angle = np.radians(.8*shake[2, i])
        c, s = zoom*np.cos(angle), zoom*np.sin(angle)
        cx, cy = 236+40*t[i]+2.5*shake[0, i], 180+110*t[i]+2.5*shake[1, i]
        move = np.float32([[c, -s, w/2-c*cx+s*cy], [s, c, h/2-s*cx-c*cy]])
        frames.append(cv.warpAffine(image, move, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101))
    clean, noisy = folder/'sample-clean.mp4', folder/'sample.mp4'
    for path, clip_frames, crf in ((clean, frames, 10), (noisy, shrink_clip(frames, 2, fps, folder), 14)):
        fh, fw = clip_frames[0].shape[:2]
        with write_video(path, fw, fh, fps, crf=crf) as write:
            for frame in clip_frames:
                write(frame)
    return noisy, clean
