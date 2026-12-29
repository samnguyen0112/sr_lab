"""Video benchmark and the built-in sample clip.

A clean clip is shrunk, given noise and real H.264 compression, enlarged back
and compared with the original. Besides PSNR/SSIM per frame it reports flicker:
how much the error of a frame changes after following the motion to the next
one. A steady error is hard to notice; one that jumps is seen as shimmering.

benchmark_light() measures the flicker removal alone, at the clip's own size.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from srlab.bench.benchmark import _scores
from srlab.core.runtime import step
from srlab.video.deflicker import measure
from srlab.video.video_io import Clip, probe, read_frames, write_video
from srlab.video.video_sr import VIDEO_METHODS, upscale_clip

FRAMES = 24
LIGHT_FRAMES = 48  # the light is averaged over up to 31 frames
MAX_REFERENCE = 960*540
_SEED, _BLUR, _NOISE, _CRF, _BORDER = 42, .8, 3., 26, 8
_LAMP, _HERTZ, _READOUT, _EXPOSURE = .2, 100, 1/60, .08


class VideoInputError(ValueError):
    """Input clip is too small or too short to benchmark."""


def lamp(rows: int, frame: int, fps: float, rng: np.random.Generator) -> np.ndarray:
    """Light on every row under a lamp on 50 Hz mains, which pulses 100 times a second.

    The sensor reads its rows one after another within 1/60 s, so they catch
    different moments. The exposure of the whole frame also wanders by 8%.
    """
    moment = frame/fps+_READOUT*np.arange(rows)/rows
    return (1+_LAMP*np.cos(2*np.pi*_HERTZ*moment))*np.clip(rng.normal(1, _EXPOSURE), .75, 1.25)


def shrink_clip(frames: list[np.ndarray], scale: int, fps, folder: Path, flickering: bool = False) -> list[np.ndarray]:
    """Phone-like version of clean frames: smaller, noisy, compressed, on request under a flickering lamp."""
    h, w = frames[0].shape[:2]
    grain, exposure = np.random.default_rng(_SEED), np.random.default_rng(_SEED+1)
    path = folder/'degraded.mp4'
    with write_video(path, w//scale, h//scale, fps, crf=_CRF) as write:
        for n, frame in enumerate(frames):
            low = frame if scale == 1 else cv.resize(
                cv.GaussianBlur(frame, (0, 0), _BLUR*scale/2), (w//scale, h//scale), interpolation=cv.INTER_AREA)
            if flickering:  # light multiplies linear brightness; pixels store about its 2.2th root
                low = np.minimum(low*lamp(h//scale, n, float(fps), exposure)[:, None, None]**(1/2.2), 255)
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


def _measured(method: str, reference: list[np.ndarray], frames: list[np.ndarray]) -> dict:
    rows = [_scores(a, b, _BORDER) for a, b in zip(reference, frames)]
    if all(r['psnr_infinite'] for r in rows):
        psnr, psnr_infinite = None, True
    elif all(r['psnr'] is not None for r in rows):
        psnr, psnr_infinite = float(np.mean([r['psnr'] for r in rows])), False
    else:
        # Mixed clip: recover per-frame MSE instead of dropping clip PSNR when one frame is exact.
        mse = float(np.mean([0. if r['psnr_infinite'] else 255.**2 * 10.**(-r['psnr']/10.) for r in rows]))
        psnr, psnr_infinite = 10*math.log10(255.**2/mse), False
    ssim = float(np.mean([r['ssim'] for r in rows])) if all(r['ssim'] is not None for r in rows) else None
    return {'method': method, 'flicker': round(flicker(reference, frames), 3),
            'psnr': psnr, 'psnr_infinite': psnr_infinite, 'ssim': ssim}


def benchmark_video(clip: Clip, start: float, scale: int, strength: float, folder: Path) -> dict:
    length = min(FRAMES/float(clip.fps), clip.duration-start)
    h, w = clip.height, clip.width
    k = min(1., (MAX_REFERENCE/(w*h))**.5)  # crop, never resize, the reference
    h, w = (int(n*k)//(2*scale)*(2*scale) for n in (h, w))
    if min(h, w) < 40*scale:
        raise VideoInputError(f'Video chuẩn cần ít nhất {40*scale} px mỗi chiều để đo ×{scale}.')
    y, x = (clip.height-h)//2, (clip.width-w)//2
    reference = [np.ascontiguousarray(f[y:y+h, x:x+w]) for f in read_frames(clip, start, length)]
    if len(reference) < 5:
        raise VideoInputError('Cần ít nhất 5 khung hình để đo. Hãy chọn điểm bắt đầu sớm hơn.')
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
        items.append(_measured(method, reference, frames))
    return {'items': items, 'scale': scale, 'strength': strength, 'frames': len(low), 'seconds': round(seconds, 2),
            'reference': {'width': w, 'height': h},
            'degraded': {'width': w//scale, 'height': h//scale},
            'protocol': {'synthetic': True, 'blur_sigma': _BLUR*scale/2, 'noise_sigma': _NOISE, 'seed': _SEED,
                         'h264_crf': _CRF, 'border_px': _BORDER, 'channel': "BT.601 full-range Y'"}}


def benchmark_light(clip: Clip, start: float, folder: Path) -> dict:
    """Put a clean clip under a flickering lamp, correct it and compare with the original."""
    length = min(LIGHT_FRAMES/float(clip.fps), clip.duration-start)
    k = min(1., (MAX_REFERENCE/(clip.width*clip.height))**.5)
    h, w = (int(n*k)//2*2 for n in (clip.height, clip.width))
    if min(h, w) < 40:
        raise VideoInputError('Video chuẩn cần ít nhất 40 px mỗi chiều để đo.')
    y, x = (clip.height-h)//2, (clip.width-w)//2
    reference = [np.ascontiguousarray(f[y:y+h, x:x+w]) for f in read_frames(clip, start, length)]
    if len(reference) < 5:
        raise VideoInputError('Cần ít nhất 5 khung hình để đo. Hãy chọn điểm bắt đầu sớm hơn.')
    flickering = shrink_clip(reference, 1, clip.fps, folder, True)
    reference = reference[:len(flickering)]
    t = time.perf_counter()
    light = measure(flickering)
    steady = []
    for n, frame in enumerate(flickering):
        step(n, len(flickering))
        steady.append(light(n, frame))
    seconds = time.perf_counter()-t
    items = []
    for method, frames in (('original', flickering), ('deflicker', steady)):
        step(len(flickering), len(flickering))
        items.append(_measured(method, reference, frames))
    return {'items': items, 'scale': 1, 'strength': None, 'frames': len(steady), 'seconds': round(seconds, 2),
            'reference': {'width': w, 'height': h}, 'degraded': {'width': w, 'height': h},
            'protocol': {'synthetic': True, 'lamp': _LAMP, 'lamp_hz': _HERTZ, 'exposure_sigma': _EXPOSURE,
                         'noise_sigma': _NOISE, 'seed': _SEED, 'h264_crf': _CRF, 'border_px': _BORDER,
                         'channel': "BT.601 full-range Y'"}}


def make_sample(photo: Path, folder: Path, flickering: bool = False) -> tuple[Path, Path]:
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
    for path, clip_frames, crf in ((clean, frames, 10), (noisy, shrink_clip(frames, 2, fps, folder, flickering), 14)):
        fh, fw = clip_frames[0].shape[:2]
        with write_video(path, fw, fh, fps, crf=crf) as write:
            for frame in clip_frames:
                write(frame)
    return noisy, clean
