"""Video endpoints: open a clip, process part of it in the background, fetch files.

A clip takes minutes, longer than browsers wait for an answer, so /run and
/benchmark return a job id at once and the page polls /job/<id>.
"""
from __future__ import annotations

import atexit
import logging
import math
import re
import shutil
import sys
import tempfile
import time
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

import cv2 as cv
from flask import Blueprint, abort, jsonify, request, send_file

from srlab.bench.video_bench import benchmark_light, benchmark_video, make_sample
from srlab.core.engine import InferenceError, ModelError, gpu_name
from srlab.core.paths import SAMPLE
from srlab.core.runtime import WORK, Cancelled, awake, current_stage, inference_threads, job, progress, stage, step
from srlab.image.superres import SCALES
from srlab.video.deflicker import measure
from srlab.video.video_io import Clip, probe, read_frames, still_jpeg, write_video
from srlab.video.video_sr import VIDEO_METHODS, FrameNet, upscale_clip

MAX_UPLOAD = 512*1024*1024
MAX_SECONDS = 600
MAX_OUTPUT_PIXELS = 3840*2160
_KEEP_CLIPS, _KEEP_JOBS = 3, 12
_PREFIX = 'sr-lab-video-'
_ID = re.compile(r'[0-9a-f]{32}')
# Seconds per megapixel, measured on a Core Ultra 7 155H with Intel Arc. Only for the
# estimate shown before a run; corrected by the speed of finished runs.
_NET = {True: .71, False: 3.4}  # per input megapixel, on the GPU or not
_MIX, _FUSE, _WRITE = .018, .035, .007  # per output megapixel: blending with bicubic, fusion, each file
_LIGHT = .02   # per input megapixel, both passes of the flicker removal
_FRAME = .003  # per frame of any size
_START = 2.    # preparing the network
_SPARE = 10**9     # bytes always left free on the disk
_BITS = .3, .2     # per pixel of the original's copy and of a result, on the high side
_MARK = 'in-use'
STEADY = 'deflicker'  # name of the result that keeps the clip's size

video = Blueprint('video', __name__, url_prefix='/api/video')
log = logging.getLogger(__name__)
_lock = Lock()
_clips: OrderedDict[str, 'Opened'] = OrderedDict()
_jobs: OrderedDict[str, 'Task'] = OrderedDict()
_root: Path | None = None
_latest: Path | None = None  # folder of the newest finished run, the one on the page
_speed = 1.  # measured time ÷ estimate


@dataclass
class Opened:
    clip: Clip
    folder: Path
    reference: Clip | None = None  # clean version, for the sample only


@dataclass
class Task:
    clip_id: str
    folder: Path
    state: str = 'running'  # running, done, error, cancelled
    error: str = ''
    result: dict = field(default_factory=dict)


# --- Storage -----------------------------------------------------------------

def _abandoned(folder: Path) -> bool:
    """True when the server that made this temp folder is gone, e.g. its window was simply closed."""
    mark = folder/_MARK
    if sys.platform == 'win32' and mark.exists():
        try:
            mark.unlink()  # Windows refuses while a running server has it open
            return True
        except OSError:
            return False
    return time.time()-folder.stat().st_mtime > 86400


def _workspace() -> Path:
    """Private temp folder, removed on exit; also clears those left by servers that were cut off."""
    global _root
    with _lock:
        if _root is None:
            for old in Path(tempfile.gettempdir()).glob(_PREFIX+'*'):
                try:
                    if _abandoned(old):
                        shutil.rmtree(old, ignore_errors=True)
                except OSError:
                    pass
            root = _root = Path(tempfile.mkdtemp(prefix=_PREFIX))
            mark = open(root/_MARK, 'w')  # stays open as long as this server runs

            def leave():
                mark.close()
                shutil.rmtree(root, ignore_errors=True)
            atexit.register(leave)
        return _root


def _tidy() -> None:
    """Delete every result but the newest: a long one can take gigabytes. Needs _lock.

    A file the browser is still reading cannot be deleted on Windows; the next call gets it.
    """
    for opened in _clips.values():
        for folder in opened.folder.glob('*/'):
            if folder != _latest:
                shutil.rmtree(folder, ignore_errors=True)


def _check_disk(folder: Path, need: float = 0) -> None:
    free = shutil.disk_usage(folder).free
    if free < need+_SPARE:
        gb = lambda size: f'{size/1e9:.1f}'.replace('.', ',')
        raise ValueError(f'Ổ đĩa chứa thư mục tạm chỉ còn {gb(free)} GB trống, '
                         + (f'đoạn này cần khoảng {gb(need+_SPARE)} GB. ' if need else 'nên đã dừng. ')
                         + 'Hãy dọn bớt ổ đĩa hoặc chọn đoạn ngắn hơn.')


def _remember(opened: Opened) -> str:
    clip_id = uuid4().hex
    with _lock:
        _clips[clip_id] = opened
        in_use = {t.clip_id for t in _jobs.values() if t.state == 'running'}
        for old in [k for k in _clips if k not in in_use and k != clip_id][:max(0, len(_clips)-_KEEP_CLIPS)]:
            shutil.rmtree(_clips.pop(old).folder, ignore_errors=True)
    return clip_id


def _opened(clip_id: str) -> Opened:
    with _lock:
        found = _clips.get(clip_id)
        if found:
            _clips.move_to_end(clip_id)  # the least recently used clip goes first
    if found is None:
        raise ValueError('Video không còn trong bộ nhớ tạm. Hãy mở lại tệp.')
    return found


def _describe(clip_id: str, clip: Clip):
    return jsonify(id=clip_id, width=clip.width, height=clip.height, fps=float(clip.fps),
                   duration=clip.duration, audio=clip.audio, hdr=clip.hdr)


# --- Input checks ------------------------------------------------------------

def _number(name: str, default: str, low: float, high: float, message: str) -> float:
    try:
        value = float(request.form.get(name, default))
    except ValueError:
        value = math.nan
    if not low <= value <= high:
        raise ValueError(message)
    return value


def _choices(clip: Clip) -> tuple[int, float, float]:
    scale = request.form.get('scale', '')
    if scale not in map(str, (1, *SCALES)):
        raise ValueError('Chọn giữ 1×, phóng ×2 hoặc ×4.')
    strength = _number('strength', '.5', 0, 1, 'Độ mạnh phải trong khoảng 0–100%.')
    start = _number('start', '0', 0, max(0, clip.duration-.05), 'Điểm bắt đầu nằm ngoài video.')
    return int(scale), strength, start


# --- Background work ---------------------------------------------------------

def _begin(job_id: str, clip_id: str, opened: Opened, work, need: float = 0) -> None:
    """Start work(folder) in the background. `need` is the disk space for its results; 0 if it has none."""
    folder = opened.folder/job_id
    with _lock:
        if job_id in _jobs:
            raise ValueError('Mã công việc đã được dùng.')
        if any(t.state == 'running' for t in _jobs.values()):
            raise ValueError('Một video khác đang được xử lý. Hãy đợi xong hoặc bấm Dừng.')
        _tidy()
        _check_disk(opened.folder, need)
        for old in list(_jobs)[:-_KEEP_JOBS]:
            del _jobs[old]
        task = _jobs[job_id] = Task(clip_id, folder)
    folder.mkdir()

    def run():
        global _latest
        try:
            with job(job_id), WORK, inference_threads(), awake():
                step()
                task.result = work(folder)
            if need:  # until now the page could still show the run before
                with _lock:
                    _latest = folder
                    _tidy()
            task.state = 'done'
            return
        except Cancelled:
            task.error, state = 'Đã dừng xử lý.', 'cancelled'
        except (ValueError, ModelError) as error:
            task.error, state = str(error), 'error'
        except (cv.error, InferenceError, MemoryError):
            log.exception('Video job failed')
            task.error, state = 'Không đủ bộ nhớ hoặc không xử lý được video này. Hãy thử video nhỏ hơn.', 'error'
        except Exception:
            log.exception('Video job failed')
            task.error, state = 'Xử lý video bị lỗi. Xem chi tiết ở cửa sổ SR Lab trên máy tính.', 'error'
        shutil.rmtree(folder, ignore_errors=True)
        task.state = state

    Thread(target=run, name='video-'+job_id[:8], daemon=True).start()


def _uses_ai(methods) -> bool:
    return any(m in VIDEO_METHODS and m != 'vsr_bicubic' for m in methods)


def estimate(clip: Clip, frames: int, scale: int, methods, gpu: bool, steady: bool = False) -> float:
    """Seconds a run will take. estimate() in web/video.js does the same sum."""
    size = clip.width*clip.height/1e6
    out = size*scale**2
    each = _FRAME+_WRITE*out*len(methods)+_LIGHT*size*steady
    # Network and fusion overlap, but share memory and power: together they take about their sum.
    if 'vsr_fusion' in methods:
        each += _FUSE*out
    if not _uses_ai(methods):
        return .5+frames*each
    return _START+frames*(each+_NET[gpu]*size+_MIX*out)


def _space(clip: Clip, frames: int, scale: int, methods) -> float:
    """Bytes the results of a run may take."""
    original, result = _BITS
    return frames*clip.width*clip.height*(original+result*scale**2*len(methods))/8


def _process(clip: Clip, start: float, length: float, scale: int, strength: float, methods, steady: bool,
             folder: Path) -> dict:
    global _speed
    began = time.perf_counter()
    total, size = clip.frames(length), (clip.width*scale, clip.height*scale)
    sound = (clip, start, length)
    light = None
    if steady:  # needs the whole part first; reading it twice keeps memory use flat
        def watched():
            for n, frame in enumerate(read_frames(clip, start, length)):
                step(n, total)
                yield frame
        stage(1, 2)
        light = measure(watched())
        stage(2, 2)
    net = FrameNet() if _uses_ai(methods) and strength else None
    expected = estimate(clip, total, scale, methods, bool(net and net.device), steady)
    count = 0
    with ExitStack() as stack:
        before = stack.enter_context(write_video(folder/'original.mp4', clip.width, clip.height, clip.fps, 14, sound))
        write = {m: stack.enter_context(write_video(folder/f'{m}.mp4', *size, clip.fps, sound=sound)) for m in methods}

        def frames():
            nonlocal count
            for frame in read_frames(clip, start, length):
                step(count, total)
                if count % 100 == 0:
                    _check_disk(folder)
                before(frame)
                # Corrected before enlarging: optical flow expects the light to stay the same.
                yield light(count, frame) if light else frame
                count += 1

        if scale == 1:
            for frame in frames():
                write[STEADY](frame)
        else:
            for method, frame in upscale_clip(frames(), scale, methods, strength, net):
                write[method](frame)
        step(count, count)
    seconds = time.perf_counter()-began
    if net and count >= 15:
        _speed = min(4., max(.25, seconds/expected))
    return {'width': size[0], 'height': size[1], 'fps': float(clip.fps), 'frames': count,
            'seconds': round(seconds, 1), 'device': net and net.device or 'CPU',
            'flicker': round(light.amount, 4) if light else None,
            'items': [{'method': m, 'size': (folder/f'{m}.mp4').stat().st_size} for m in methods]}


# --- Endpoints ---------------------------------------------------------------

@video.get('/info')
def info():
    gpu = gpu_name()
    return jsonify(device=gpu or 'CPU', gpu=bool(gpu), speed=_speed, net=_NET[bool(gpu)], mix=_MIX,
                   fuse=_FUSE, write=_WRITE, light=_LIGHT, frame=_FRAME, start=_START, max_seconds=MAX_SECONDS, max_output=MAX_OUTPUT_PIXELS)


@video.post('/open')
def open_clip():
    file = request.files.get('video')
    if file is None:
        raise ValueError('Hãy chọn một video MP4, MOV, MKV, WebM hoặc AVI.')
    folder = Path(tempfile.mkdtemp(dir=_workspace()))
    try:
        path = folder/'input'  # the user's file name is never used on disk
        file.save(path)
        clip = probe(path)
        if clip.duration < .1:
            raise ValueError('Video quá ngắn.')
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return _describe(_remember(Opened(clip, folder)), clip)


@video.post('/sample')
def open_sample():
    folder = Path(tempfile.mkdtemp(dir=_workspace()))
    noisy, clean = make_sample(SAMPLE, folder, request.form.get('flicker') == '1')
    clip = probe(noisy)
    return _describe(_remember(Opened(clip, folder, probe(clean))), clip)


@video.get('/clip/<clip_id>/file')
def clip_file(clip_id):
    return send_file(_opened(clip_id).clip.path, mimetype='video/mp4', conditional=True)


@video.get('/clip/<clip_id>/frame')
def clip_frame(clip_id):
    at = request.args.get('t', 0., float)
    return still_jpeg(_opened(clip_id).clip, at if math.isfinite(at) else 0.), {'Content-Type': 'image/jpeg'}


@video.post('/run')
def run_clip():
    clip_id, job_id = request.form.get('id', ''), request.form.get('job', '')
    if not _ID.fullmatch(job_id):
        raise ValueError('Mã công việc không hợp lệ.')
    opened = _opened(clip_id)
    clip = opened.clip
    scale, strength, start = _choices(clip)
    steady = request.form.get('deflicker') == '1'
    if scale == 1 and not steady:
        raise ValueError('Giữ 1× chỉ dùng để khử nhấp nháy ánh sáng. Hãy bật mục đó hoặc chọn phóng ×2, ×4.')
    methods = (STEADY,) if scale == 1 else tuple(dict.fromkeys(request.form.get('methods', 'vsr_fusion').split(',')))
    if scale > 1 and any(m not in VIDEO_METHODS for m in methods):
        raise ValueError('Phương pháp phóng video không hợp lệ.')
    length = _number('length', '5', .1, MAX_SECONDS, f'Đoạn xử lý dài tối đa {MAX_SECONDS//60} phút.')
    if clip.width*clip.height*scale**2 > MAX_OUTPUT_PIXELS:
        raise ValueError((f'Video quá lớn để phóng ×{scale}.' if scale > 1 else 'Video quá lớn.')
                         + ' Kết quả tối đa là 4K (3840 × 2160 px).')
    length = min(length, clip.duration-start)
    _begin(job_id, clip_id, opened,
           lambda folder: _process(clip, start, length, scale, strength, methods, steady, folder),
           _space(clip, clip.frames(length), scale, methods))
    return jsonify(job=job_id), 202


@video.post('/benchmark')
def benchmark_clip():
    clip_id, job_id = request.form.get('id', ''), request.form.get('job', '')
    if not _ID.fullmatch(job_id):
        raise ValueError('Mã công việc không hợp lệ.')
    opened = _opened(clip_id)
    clip = opened.reference or opened.clip
    scale, strength, start = _choices(clip)
    _begin(job_id, clip_id, opened, lambda folder: benchmark_light(clip, start, folder) if scale == 1
           else benchmark_video(clip, start, scale, strength, folder))
    return jsonify(job=job_id), 202


@video.get('/job/<job_id>')
def job_status(job_id):
    with _lock:
        task = _jobs.get(job_id)
    if task is None:
        abort(404)
    done, total = progress(job_id)
    number, of = current_stage(job_id)
    return jsonify(state=task.state, done=done, total=total, stage=number, stages=of, error=task.error,
                   result=task.result)


@video.get('/job/<job_id>/<name>.mp4')
def job_file(job_id, name):
    with _lock:
        task = _jobs.get(job_id)
    if task is None or task.state != 'done' or name not in ('original', STEADY, *VIDEO_METHODS):
        abort(404)
    path = task.folder/f'{name}.mp4'
    if not path.is_file():
        abort(404)
    response = send_file(path, mimetype='video/mp4', conditional=True)
    del response.headers['Content-Disposition']  # its file name would win over the page's own
    return response


@video.app_errorhandler(404)
def missing(error):
    return jsonify(error='Không tìm thấy nội dung này.'), 404
