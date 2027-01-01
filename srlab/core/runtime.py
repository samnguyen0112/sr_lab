"""CPU threads, progress and cancellation shared by the tiled AI models.

The web app opens a job around each request. Models walk their tiles with
tiles(), which reports progress and stops the work once the job is cancelled.
Outside a job (tests, evaluate_v4.py) both are no-ops.
"""
from __future__ import annotations

import ctypes
import os
import sys
from collections import OrderedDict
from contextlib import contextmanager
from threading import Lock, local

import cv2 as cv

REACH = 64  # pixels around a marked area that later filters may still read
THREADS = min(8, os.cpu_count() or 2)
_MAX_JOBS = 64
_lock = Lock()
_jobs: OrderedDict[str, 'Job'] = OrderedDict()
_active = local()
WORK = Lock()  # held by whichever request or video job is computing


class Cancelled(Exception):
    """The user stopped this job."""


class Job:
    def __init__(self):
        self.done = self.total = 0
        self.stage = (1, 1)  # which part of a chained job, out of how many
        self.cancelled = False
        self.users = 0


def _entry(job_id: str, users: int = 0) -> Job:
    with _lock:
        entry = _jobs.setdefault(job_id, Job())
        entry.users += users
        while len(_jobs) > _MAX_JOBS:
            _jobs.popitem(last=False)
        return entry


@contextmanager
def job(job_id: str):
    """Track the current thread's work. An empty id runs without tracking."""
    entry = _entry(job_id, 1) if job_id else None
    _active.job = entry
    try:
        yield
    finally:
        _active.job = None
        if entry is not None:
            with _lock:
                entry.users -= 1
                if entry.users <= 0 and _jobs.get(job_id) is entry:
                    del _jobs[job_id]


def cancel(job_id: str) -> None:
    # Creates the entry if needed: Stop may arrive before the upload finishes.
    _entry(job_id).cancelled = True


def progress(job_id: str) -> tuple[int, int]:
    with _lock:
        entry = _jobs.get(job_id)
    return (entry.done, entry.total) if entry else (0, 0)


def current_stage(job_id: str) -> tuple[int, int]:
    with _lock:
        entry = _jobs.get(job_id)
    return entry.stage if entry else (1, 1)


def stage(number: int, of: int) -> None:
    """Start the next part of a chained job; its tiles count from zero again."""
    entry = getattr(_active, 'job', None)
    if entry is not None:
        entry.stage = number, of
    step()


def step(done: int = 0, total: int = 0) -> None:
    entry = getattr(_active, 'job', None)
    if entry is None:
        return
    if not getattr(_active, 'aside', False):
        entry.done, entry.total = done, total
    if entry.cancelled:
        raise Cancelled


@contextmanager
def only(area):
    """Let tiles() skip what lies outside this weight map; None means the whole photo."""
    _active.area = area
    try:
        yield
    finally:
        _active.area = None


@contextmanager
def aside():
    """For a look at parts of a photo: no limit to an area, and progress stays as it was."""
    area, _active.area, _active.aside = getattr(_active, 'area', None), None, True
    try:
        yield
    finally:
        _active.area, _active.aside = area, False


def tiles(h: int, w: int, size: int):
    """Yield the top-left corner of every tile, row by row."""
    corners = [(y, x) for y in range(0, h, size) for x in range(0, w, size)]
    area = getattr(_active, 'area', None)
    if area is not None:
        corners = [(y, x) for y, x in corners
                   if area[max(0, y-REACH):y+size+REACH, max(0, x-REACH):x+size+REACH].any()]
    for n, corner in enumerate(corners):
        step(n, len(corners))
        yield corner
    step(len(corners), len(corners))


def stay_awake(on: bool) -> None:
    if sys.platform == 'win32':  # ES_CONTINUOUS, with or without ES_SYSTEM_REQUIRED; counts for this thread
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


@contextmanager
def awake():
    """Keep Windows from going to sleep on its own meanwhile. The screen may still turn off."""
    stay_awake(True)
    try:
        yield
    finally:
        stay_awake(False)


@contextmanager
def inference_threads():
    """Resizing and motion search gain from more cores than the light filters, which stay at 2."""
    before = cv.getNumThreads()
    cv.setNumThreads(THREADS)
    try:
        yield
    finally:
        cv.setNumThreads(before)
