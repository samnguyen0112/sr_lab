"""app.py for the tests in phone.test.mjs: the AI steps take a fixed time instead of their own.

A test can then break in while one is going on, and needs neither the networks nor a graphics chip.
"""
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)

import restore
import superres
import video_io
from runtime import step

SECONDS = {'learned': 4, 'ml_denoise': 40, 'sr_ai': 3}
_restore, _upscale, _read = restore.restore_image, superres.upscale_rgb, video_io.read_frames


def work(seconds):
    for n in range(seconds*20):
        step(n, seconds*20)
        time.sleep(.05)


def restore_image(rgb, method, *rest):
    if method in SECONDS:
        work(SECONDS[method])
        method = 'photo'
    return _restore(rgb, method, *rest)


def upscale_rgb(rgb, scale, method, *rest):
    if method in SECONDS:
        work(SECONDS[method])
        method = 'sr_bicubic'
    return _upscale(rgb, scale, method, *rest)


def read_frames(*args):
    for frame in _read(*args):
        time.sleep(.04)
        yield frame


# Before app.py and video_api.py take these names over.
restore.restore_image, superres.upscale_rgb, video_io.read_frames = restore_image, upscale_rgb, read_frames
runpy.run_path(str(ROOT/'app.py'), run_name='__main__')
