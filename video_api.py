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

from runtime import WORK, Cancelled, inference_threads, job, progress, step
from superres import SCALES
from video_bench import benchmark_video, make_sample
from video_io import Clip, probe, read_frames, still_jpeg, write_video
from video_sr import VIDEO_METHODS, FrameNet, gpu_name, upscale_clip

MAX_UPLOAD = 512*1024*1024
MAX_SECONDS = 20
MAX_OUTPUT_PIXELS = 3840*2160
_KEEP_CLIPS, _KEEP_JOBS = 3, 12
_PREFIX = 'sr-lab-video-'
_ID = re.compile(r'[0-9a-f]{32}')
_PHOTO = Path(__file__).resolve().parent/'examples'/'nasa-astronaut.png'
# Seconds per megapixel, measured on Intel Arc / 8 CPU threads. Only for the
# estimate shown before a run; corrected by the speed of finished runs.
_NET = {True: 1.25, False: 12.5}
_FUSE, _WRITE, _START = .11, .03, 3.

video = Blueprint('video', __name__, url_prefix='/api/video')
log = logging.getLogger(__name__)
_lock = Lock()
_clips: OrderedDict[str, 'Opened'] = OrderedDict()
_jobs: OrderedDict[str, 'Task'] = OrderedDict()
_root: Path | None = None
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

def _workspace() -> Path:
    """Private temp folder, removed on exit; also clears those of old crashes."""
    global _root
    with _lock:
        if _root is None:
            for old in Path(tempfile.gettempdir()).glob(_PREFIX+'*'):
                try:
                    if time.time()-old.stat().st_mtime > 86400:
                        shutil.rmtree(old, ignore_errors=True)
                except OSError:
                    pass
            _root = Path(tempfile.mkdtemp(prefix=_PREFIX))
            atexit.register(shutil.rmtree, _root, ignore_errors=True)
        return _root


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
    if scale not in map(str, SCALES):
        raise ValueError('Chọn hệ số phóng ×2 hoặc ×4.')
    strength = _number('strength', '.5', 0, 1, 'Độ mạnh phải trong khoảng 0–100%.')
    start = _number('start', '0', 0, max(0, clip.duration-.05), 'Điểm bắt đầu nằm ngoài video.')
    return int(scale), strength, start


# --- Background work ---------------------------------------------------------

def _begin(job_id: str, clip_id: str, opened: Opened, work) -> None:
    folder = opened.folder/job_id
    with _lock:
        if job_id in _jobs:
            raise ValueError('Mã công việc đã được dùng.')
        if any(t.state == 'running' for t in _jobs.values()):
            raise ValueError('Một video khác đang được xử lý. Hãy đợi xong hoặc bấm Dừng.')
        for old in [k for k, t in _jobs.items() if t.clip_id == clip_id] + list(_jobs)[:-_KEEP_JOBS]:
            if old in _jobs:  # the page drops old results before it starts a run
                shutil.rmtree(_jobs.pop(old).folder, ignore_errors=True)
        task = _jobs[job_id] = Task(clip_id, folder)
    folder.mkdir()

    def run():
        try:
            with job(job_id), WORK, inference_threads():
                step()
                task.result = work(folder)
            task.state = 'done'
            return
        except Cancelled:
            task.error, state = 'Đã dừng xử lý.', 'cancelled'
        except ValueError as error:
            task.error, state = str(error), 'error'
        except (cv.error, MemoryError):
            log.exception('Video job failed')
            task.error, state = 'Không đủ bộ nhớ hoặc không xử lý được video này. Hãy thử video nhỏ hơn.', 'error'
        except Exception:
            log.exception('Video job failed')
            task.error, state = 'Xử lý video bị lỗi. Xem chi tiết ở cửa sổ chạy app.py.', 'error'
        shutil.rmtree(folder, ignore_errors=True)
        task.state = state

    Thread(target=run, name='video-'+job_id[:8], daemon=True).start()


def estimate(clip: Clip, frames: int, scale: int, methods, gpu: bool) -> float:
    size = clip.width*clip.height/1e6
    per_frame = _WRITE*size*scale**2*len(methods)
    if any(m != 'vsr_bicubic' for m in methods):
        per_frame += _NET[gpu]*size
    if 'vsr_fusion' in methods:
        per_frame += _FUSE*size*scale**2
    return _START+frames*per_frame


def _process(clip: Clip, start: float, length: float, scale: int, strength: float, methods, folder: Path) -> dict:
    global _speed
    began = time.perf_counter()
    total, size = clip.frames(length), (clip.width*scale, clip.height*scale)
    sound = (clip, start, length)
    net = FrameNet() if any(m != 'vsr_bicubic' for m in methods) and strength else None
    expected = estimate(clip, total, scale, methods, bool(net and net.device))
    count = 0
    with ExitStack() as stack:
        before = stack.enter_context(write_video(folder/'original.mp4', clip.width, clip.height, clip.fps, 14, sound))
        write = {m: stack.enter_context(write_video(folder/f'{m}.mp4', *size, clip.fps, sound=sound)) for m in methods}

        def frames():
            nonlocal count
            for frame in read_frames(clip, start, length):
                step(count, total)
                before(frame)
                yield frame
                count += 1

        for method, frame in upscale_clip(frames(), scale, methods, strength, net):
            write[method](frame)
        step(count, count)
    seconds = time.perf_counter()-began
    if net and count >= 15:
        _speed = min(4., max(.25, seconds/expected))
    return {'width': size[0], 'height': size[1], 'fps': float(clip.fps), 'frames': count,
            'seconds': round(seconds, 1), 'device': _short(net.device) if net and net.device else 'CPU',
            'items': [{'method': m, 'size': (folder/f'{m}.mp4').stat().st_size} for m in methods]}


def _short(name: str) -> str:
    return re.sub(r'\((R|TM|C)\)', '', name).strip()


# --- Endpoints ---------------------------------------------------------------

@video.get('/info')
def info():
    gpu = gpu_name()
    return jsonify(device=_short(gpu) or 'CPU', gpu=bool(gpu), speed=_speed, net=_NET[bool(gpu)], fuse=_FUSE,
                   write=_WRITE, start=_START, max_seconds=MAX_SECONDS, max_output=MAX_OUTPUT_PIXELS)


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
    noisy, clean = make_sample(_PHOTO, folder)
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
    methods = tuple(dict.fromkeys(request.form.get('methods', 'vsr_fusion').split(',')))
    if any(m not in VIDEO_METHODS for m in methods):
        raise ValueError('Phương pháp phóng video không hợp lệ.')
    length = _number('length', '5', .1, MAX_SECONDS, f'Đoạn xử lý dài tối đa {MAX_SECONDS} giây.')
    if clip.width*clip.height*scale**2 > MAX_OUTPUT_PIXELS:
        raise ValueError(f'Video quá lớn để phóng ×{scale}. Kết quả tối đa là 4K (3840 × 2160 px).')
    length = min(length, clip.duration-start)
    _begin(job_id, clip_id, opened,
           lambda folder: _process(clip, start, length, scale, strength, methods, folder))
    return jsonify(job=job_id), 202


@video.post('/benchmark')
def benchmark_clip():
    clip_id, job_id = request.form.get('id', ''), request.form.get('job', '')
    if not _ID.fullmatch(job_id):
        raise ValueError('Mã công việc không hợp lệ.')
    opened = _opened(clip_id)
    clip = opened.reference or opened.clip
    scale, strength, start = _choices(clip)
    _begin(job_id, clip_id, opened, lambda folder: benchmark_video(clip, start, scale, strength, folder))
    return jsonify(job=job_id), 202


@video.get('/job/<job_id>')
def job_status(job_id):
    with _lock:
        task = _jobs.get(job_id)
    if task is None:
        abort(404)
    done, total = progress(job_id)
    return jsonify(state=task.state, done=done, total=total, error=task.error, result=task.result)


@video.get('/job/<job_id>/<name>.mp4')
def job_file(job_id, name):
    with _lock:
        task = _jobs.get(job_id)
    if task is None or task.state != 'done' or name not in ('original', *VIDEO_METHODS):
        abort(404)
    path = task.folder/f'{name}.mp4'
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype='video/mp4', conditional=True)


@video.app_errorhandler(404)
def missing(error):
    return jsonify(error='Không tìm thấy nội dung này.'), 404
