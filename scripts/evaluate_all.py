"""Measure repair, enlarging and video in one run, with speed and memory.

It joins the measurements the tool already has, runs them on the same built-in
samples every time, saves JSON and CSV, and compares with a fixed baseline.
Quality is measured on simulated damage, so a better score is not yet a better
photo: look at real ones before changing a method.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # when run by path, only scripts/ is searched

from scripts.evaluate_v4 import REGRESSION_PSNR, REGRESSION_SSIM, evaluate, fixtures
from srlab.bench.superres_bench import SR_DEGRADATIONS, benchmark_sr
from srlab.bench.video_bench import VideoInputError, benchmark_light, benchmark_video, make_sample
from srlab.core.runtime import awake
from srlab.image.photo import from_16bit_gray
from srlab.image.recommendations import denoise_level
from srlab.image.restore import RESTORATION_METHODS, restore_image
from srlab.image.superres import SR_METHODS, upscale_rgb
from srlab.video.video_io import VideoError, probe
from srlab.video.video_sr import FrameNet, upscale_clip

PHOTO = ROOT/'examples'/'nasa-astronaut.png'
PHOTO_SIDE = 384                 # own photos: the middle, at most this large
STRENGTH, VIDEO_STRENGTH = .55, .5  # where the sliders start
COLUMNS = ('part', 'sample', 'source', 'condition', 'seed', 'scale', 'method', 'strength', 'width', 'height',
           'psnr', 'psnr_paper', 'psnr_infinite', 'ssim', 'flicker', 'ms', 'fps', 'ram_mb', 'gpu_mb', 'device', 'note')
_KEY = COLUMNS[:10]              # what two runs must share to be compared
BASELINES = ('input', 'sr_bicubic', 'vsr_bicubic', 'original')
SIZES = ((320, 180), (640, 360), (1280, 720), (1920, 1080))
JOBS = (*(('video', *size) for size in SIZES),
        *((job, *size) for job in ('repair', 'enlarge') for size in SIZES[2:]))
# Peak memory of one job: MB + KB per input pixel, from measurements on an Intel Arc.
# Photos go through the network in tiles, so their size hardly matters.
_ROOM = {'video': (250, 1.3), 'repair': (370, .05), 'enlarge': (430, .05)}
_PHOTOS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', '.heic', '.heif'}
_VIDEOS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.ts', '.flv'}
_MB = 2**20
_SPEED_TIMEOUT = 600
_SPEED_TAG = 'SR_LAB_SPEED_JSON:'
_BUILTIN_SAMPLES = {
    'repair': {'portrait', 'detail', 'chart', 'night'},
    'enlarge': {'photo', 'chart', 'night'},
    'video': {'sample-clean.mp4'},
}


def _row(**values) -> dict:
    return {**dict.fromkeys(COLUMNS), **values}


# --- Samples -----------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    name: str
    source: str  # start of the checksum: two pictures may share a name
    rgb: np.ndarray
    parts: tuple[str, ...] = ('repair', 'enlarge')


def night() -> np.ndarray:
    """Small lights on black. Average scores have risen before while such lights vanished."""
    side = 256
    rng = np.random.default_rng(5)
    y, x = np.mgrid[:side, :side].astype(np.float32)
    out = np.dstack([5+y*.03, 6+y*.035, 11+y*.05])
    for left in range(0, side, 32):
        top = int(rng.integers(40, 130))
        out[top:170, left+2:left+30] = rng.uniform(14, 26, 3)
        for row in range(top+6, 164, 9):
            for column in range(left+6, left+26, 7):
                if rng.random() < .4:
                    out[row:row+3, column:column+2] = (236, 196, 122)
    colours = np.array([(255, 70, 60), (70, 235, 110), (90, 140, 255), (255, 240, 220)])
    for row in range(182, 250, 6):
        for column in range(6, 250, 6):
            out[row, column] = colours[rng.integers(4)]
    for cx, cy in ((60, 26), (196, 34)):
        glow = 235*np.exp(-((x-cx)**2+(y-cy)**2)/(2*5**2))
        out += glow[..., None]*np.float32([1, .88, .66])
    return np.uint8(np.clip(np.rint(out), 0, 255))


def _files(paths: Iterable[Path], kinds: set[str]) -> list[Path]:
    """Folders stand for the photos or clips directly inside them."""
    found = []
    for path in paths:
        found += sorted(p for p in path.iterdir() if p.suffix.lower() in kinds) if path.is_dir() else [path]
    return found


def _read(path: Path) -> np.ndarray:
    try:
        if path.suffix.lower() in ('.heic', '.heif'):
            from pillow_heif import register_heif_opener
            register_heif_opener()
        with Image.open(path) as image:
            rgb = np.array(from_16bit_gray(ImageOps.exif_transpose(image)).convert('RGB'))
    except OSError as error:
        raise ValueError(f'Không đọc được ảnh {path.name}. Hãy bỏ tệp này ra hoặc chọn ảnh khác.') from error
    if min(rgb.shape[:2]) < 32:  # halved, a smaller one has too little left to enlarge
        raise ValueError(f'Ảnh {path.name} quá nhỏ để đo. Hãy chọn ảnh có mỗi cạnh từ 32 px.')
    h, w = (min(n, PHOTO_SIDE) for n in rgb.shape[:2])
    y, x = (rgb.shape[0]-h)//2, (rgb.shape[1]-w)//2
    return np.ascontiguousarray(rgb[y:y+h, x:x+w])


def photo_samples(own: Iterable[Path] = ()) -> list[Sample]:
    """The built-in pictures, then the middle of each of your own."""
    small = dict(fixtures(PHOTO))
    with Image.open(PHOTO) as image:
        whole = np.array(image.convert('RGB'))
    found = [(name, small[name], ('repair',)) for name in ('portrait', 'detail')]
    found.append(('photo', whole, ('enlarge',)))
    found += [(name, rgb, ('repair', 'enlarge')) for name, rgb in (('chart', small['chart']), ('night', night()))]
    found += [(path.name, _read(path), ('repair', 'enlarge')) for path in _files(own, _PHOTOS)]
    return [Sample(name, sha256(rgb.tobytes()).hexdigest()[:12], rgb, parts) for name, rgb, parts in found]


# --- Quality -----------------------------------------------------------------

def paper_psnr(psnr: float | None) -> float | None:
    """The same error on luma of 16–235, as most papers report it; ours uses 0–255."""
    return None if psnr is None else psnr+20*math.log10(255/219)


def _scored(item: dict) -> dict:
    psnr = item['psnr']
    return {'method': item['method'], 'psnr': psnr, 'psnr_paper': paper_psnr(psnr),
            'psnr_infinite': item.get('psnr_infinite', False), 'ssim': item['ssim'],
            'flicker': item.get('flicker'), 'ms': item.get('ms')}


def _repair(rgb, method, strength, params):
    """As the page does it, with the noise level chosen for each photo."""
    return restore_image(rgb, method, strength, params, denoise_level(rgb) if method == 'learned' else 1.)


def _enlarge(rgb, scale, method, strength):
    return upscale_rgb(rgb, scale, method, strength, denoise_level(rgb, scale) if method == 'sr_ai' else 1.)


def repair_rows(samples: list[Sample], methods=RESTORATION_METHODS, run: Callable = _repair) -> list[dict]:
    rows = []
    for sample in samples:
        for case in evaluate([(sample.name, sample.rgb)], list(methods), STRENGTH, run):
            rows += [_row(part='repair', sample=sample.name, source=sample.source, condition=case['profile'],
                          seed=case['seed'], scale=1, strength=STRENGTH, width=case['width'], height=case['height'],
                          **_scored(item)) for item in case['items']]
    return rows


def enlarge_rows(samples: list[Sample], methods=SR_METHODS, run: Callable = _enlarge) -> list[dict]:
    rows = []
    for sample in samples:
        for scale in (2, 4):
            if min(sample.rgb.shape[:2]) < 16*scale:
                rows.append(_row(part='enlarge', sample=sample.name, source=sample.source, scale=scale,
                                 width=sample.rgb.shape[1], height=sample.rgb.shape[0],
                                 note=f'Ảnh quá nhỏ để đo ×{scale} (cần mỗi cạnh từ {16*scale} px).'))
                continue
            for condition in SR_DEGRADATIONS:
                report = benchmark_sr(sample.rgb, list(methods), scale, STRENGTH, condition, run)
                rows += [_row(part='enlarge', sample=sample.name, source=sample.source, condition=condition,
                              scale=scale, strength=STRENGTH, **report['reference'], **_scored(item))
                         for item in report['items']]
    return rows


def video_rows(own: Iterable[Path] = ()) -> list[dict]:
    """AI against bicubic at ×2 and ×4, and the flicker removal under a simulated lamp."""
    rows = []
    with TemporaryDirectory() as name:
        folder = Path(name)
        for path in (make_sample(PHOTO, folder)[1], *own):
            with path.open('rb') as handle:
                source = file_digest(handle, 'sha256').hexdigest()[:12]
            for scale in (2, 4, 1):
                about = {'part': 'video', 'sample': path.name, 'source': source, 'scale': scale,
                         'condition': 'lamp' if scale == 1 else 'phone',
                         'strength': None if scale == 1 else VIDEO_STRENGTH}
                try:
                    clip = probe(path)
                    report = (benchmark_light(clip, 0, folder) if scale == 1 else
                              benchmark_video(clip, 0, scale, VIDEO_STRENGTH, folder))
                except (VideoError, VideoInputError) as error:  # too small, too short or unreadable
                    rows.append(_row(**about, note=str(error)))
                    continue
                rows += [_row(**about, **report['reference'], **_scored(item)) for item in report['items']]
    return rows


# --- Speed and memory --------------------------------------------------------

def free_mb() -> float:
    """Memory Windows can still give out; elsewhere unknown, so nothing is skipped."""
    if sys.platform != 'win32':
        return math.inf

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    *((name, ctypes.c_ulonglong) for name in ('total', 'free', 'a', 'b', 'c', 'd', 'e'))]
    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.free/_MB


def peak_mb() -> float | None:
    """The most memory this process has used so far."""
    if sys.platform != 'win32':
        return None

    class Counters(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('faults', ctypes.c_ulong),
                    *((name, ctypes.c_size_t) for name in ('peak', 'now', 'a', 'b', 'c', 'd', 'e', 'f'))]
    counters = Counters(length=ctypes.sizeof(Counters))
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
    kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.length)
    return round(counters.peak/_MB, 1)


def _gpu_mb() -> float | None:
    """Memory OpenVINO holds on the GPU. An integrated one takes it from the same RAM."""
    from srlab.core.engine import _core, gpu_name
    if not gpu_name():
        return None
    return round(sum(_core().get_property('GPU', 'GPU_MEMORY_STATISTICS').values())/_MB, 1)


def _scene(w: int, h: int) -> np.ndarray:
    """The sample photo, mirrored until it fills the size."""
    with Image.open(PHOTO) as image:
        rgb = np.array(image.convert('RGB'))
    return np.pad(rgb, ((0, max(0, h-rgb.shape[0])), (0, max(0, w-rgb.shape[1])), (0, 0)), 'symmetric')[:h, :w]


def measure_speed(job: str, w: int, h: int) -> list[dict]:
    """Time one job in this process. The first run prepares the model and is not counted."""
    about = {'part': 'speed', 'condition': job, 'scale': 1 if job == 'repair' else 2, 'width': w, 'height': h}
    if job != 'video':
        from srlab.core.engine import _prepared
        photo = _scene(w, h)
        scale = 1 if job == 'repair' else 2
        level = denoise_level(photo, scale)
        method, run = (('learned', lambda: restore_image(photo, 'learned', STRENGTH, denoise=level))
                       if job == 'repair' else
                       ('sr_ai', lambda: upscale_rgb(photo, 2, 'sr_ai', STRENGTH, level)))
        run()
        start = time.perf_counter()
        run()
        ms = 1000*(time.perf_counter()-start)
        last = next(reversed(_prepared.items()), None)
        device = 'GPU' if last and last[0][2] == 'GPU' and last[1] is not None else 'CPU'
        return [_row(**about, method=method, strength=STRENGTH, ms=round(ms, 3),
                     ram_mb=peak_mb(), gpu_mb=_gpu_mb(), device=device)]
    count = 12 if w*h < 500_000 else 6
    scene = _scene(w+3*count, h+2*count)
    frames = [np.ascontiguousarray(scene[2*n:2*n+h, 3*n:3*n+w]) for n in range(count)]
    rows, net = [], None
    # From light to heavy: the peak of a process only grows, so each row shows its own.
    for method in ('vsr_bicubic', 'vsr_frame', 'vsr_fusion'):
        if method == 'vsr_frame':
            net = FrameNet()
            net.upscale(frames[0], 2, VIDEO_STRENGTH)
        start = time.perf_counter()
        for _ in upscale_clip(iter(frames), 2, (method,), VIDEO_STRENGTH, net):
            pass
        seconds = (time.perf_counter()-start)/count
        rows.append(_row(**about, method=method, strength=VIDEO_STRENGTH, ms=round(1000*seconds, 3),
                         fps=round(1/seconds, 3), ram_mb=peak_mb(), gpu_mb=net and _gpu_mb(),
                         device=net and ('GPU' if net.device else 'CPU')))
    return rows


def _parse_speed(stdout: str) -> list[dict] | None:
    """Pull the tagged JSON payload out of child stdout so stray library logs cannot break it."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(_SPEED_TAG):
            try:
                data = json.loads(line[len(_SPEED_TAG):])
            except ValueError:
                return None
            return data if isinstance(data, list) and all(isinstance(r, dict) for r in data) else None
    return None


def speed_rows(jobs=JOBS) -> list[dict]:
    """One process per job, one after another: peaks stay apart and jobs do not slow each other."""
    rows = []
    for job, w, h in jobs:
        base, per_pixel = _ROOM[job]
        need, free = base+per_pixel*w*h/1024, free_mb()
        note = None
        if free < need:
            note = f'Bỏ qua: cần khoảng {need:.0f} MB RAM trống, đang có {free:.0f} MB. Hãy đóng bớt ứng dụng.'
        else:
            try:
                done = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), '--speed-job', job, str(w), str(h)],
                    capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=_SPEED_TIMEOUT)
            except subprocess.TimeoutExpired:
                note = f'Không chạy được: quá thời gian giới hạn {_SPEED_TIMEOUT} giây.'
            else:
                if done.returncode == 0:
                    parsed = _parse_speed(done.stdout)
                    if parsed is not None:
                        rows += parsed
                        continue
                    note = 'Không chạy được: kết quả từ tiến trình con không đọc được.'
                else:
                    note = 'Không chạy được: '+(done.stderr.strip().splitlines() or ['không rõ lý do'])[-1]
        rows.append(_row(part='speed', condition=job, method=job, width=w, height=h, note=note))
    return rows


PARTS = {
    'repair': lambda photos, videos: repair_rows([s for s in photos if 'repair' in s.parts]),
    'enlarge': lambda photos, videos: enlarge_rows([s for s in photos if 'enlarge' in s.parts]),
    'video': lambda photos, videos: video_rows(videos),
    'speed': lambda photos, videos: speed_rows(),
}
_TITLES = {'repair': 'Phục hồi 1×', 'enlarge': 'Phóng ảnh', 'video': 'Video', 'speed': 'Tốc độ và bộ nhớ'}


# --- Summary and comparison --------------------------------------------------

def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return float(np.mean(known)) if known else None


def summarize(rows: list[dict]) -> list[dict]:
    """Mean and worst case of every method against doing nothing, or against bicubic."""
    def case(row):
        return tuple(row[k] for k in _KEY if k not in ('method', 'strength'))

    rows = [r for r in rows if r['part'] != 'speed' and r['ssim'] is not None]
    base = {case(r): r for r in rows if r['method'] in BASELINES}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r['part'], r['condition'], r['scale'], r['method']), []).append(r)
    result = []
    for (part, condition, scale, method), members in groups.items():
        gains = []
        for r in members:
            b = base.get(case(r))
            if b is not None:
                psnr = None if None in (r['psnr'], b['psnr']) else r['psnr']-b['psnr']
                gains.append((psnr, r['ssim']-b['ssim'], r['sample']))
        known = [g for g in gains if g[0] is not None]
        worst = min(known, key=lambda g: g[0]) if known else min(gains, key=lambda g: g[1], default=(None,)*3)
        worst_ssim = min(gains, key=lambda g: g[1], default=(None,)*3)
        all_inf = bool(members) and all(r.get('psnr_infinite') for r in members)
        result.append({
            'part': part, 'condition': condition, 'scale': scale, 'method': method, 'n': len(members),
            'psnr': _mean(r['psnr'] for r in members), 'psnr_infinite': all_inf,
            'ssim': _mean(r['ssim'] for r in members),
            'flicker': _mean(r['flicker'] for r in members), 'gain': _mean(g[0] for g in gains),
            'worst': worst[0], 'worst_ssim': worst_ssim[1],
            'worst_sample': worst[2], 'worst_ssim_sample': worst_ssim[2]})
    return result


def _changed(measure: str, old: float, new: float) -> bool | None:
    """True if worse, False if better, None if within what one run differs from the next."""
    if old == new:
        return None
    if measure in ('ms', 'ram_mb'):
        # The same code varied up to 37% in speed and 20% in video RAM between runs.
        limit, least = {'ms': (1.5, 10), 'ram_mb': (1.35, 0)}[measure]
        return new > old if max(old, new) > limit*min(old, new) and abs(new-old) > least else None
    drop = new-old if measure == 'flicker' else old-new
    limit = {'psnr': REGRESSION_PSNR, 'ssim': REGRESSION_SSIM, 'flicker': .05}[measure]
    return drop > 0 if abs(drop) > limit else None


def _measured_row(row: dict) -> bool:
    if row.get('note'):
        return False
    if row.get('part') == 'speed':
        return row.get('ms') is not None
    return any((row.get('psnr') is not None, row.get('psnr_infinite'),
                row.get('ssim') is not None, row.get('flicker') is not None))


def compare(old: list[dict], new: list[dict], active_samples: set[tuple] | None = None) -> dict:
    """What changed, disappeared or is newly added for the same picture, damage, size and method."""
    def value(row, measure):
        return math.inf if measure == 'psnr' and row.get('psnr_infinite') else row.get(measure)

    before = {tuple(r.get(k) for k in _KEY): r for r in old if _measured_row(r)}
    after = {tuple(r.get(k) for k in _KEY): r for r in new if _measured_row(r)}
    ram_skipped_jobs = {
        (r.get('condition'), r.get('width'), r.get('height'))
        for r in new
        if r.get('part') == 'speed' and (r.get('note') or '').startswith('Bỏ qua:')
    }
    all_ram_skipped = bool(new) and all(
        r.get('part') == 'speed' and (r.get('note') or '').startswith('Bỏ qua:') for r in new
    )
    active = active_samples if active_samples is not None else {
        (r.get('part'), r.get('sample'), r.get('source')) for r in new
    }
    changes, missing, extra, skipped, skipped_ram, matched = [], [], [], set(), set(), 0
    for key, r in after.items():
        b = before.get(key)
        if b is None:
            extra.append({k: r.get(k) for k in _KEY})
            continue
        matched += 1
        for measure in ('ms', 'ram_mb') if r['part'] == 'speed' else ('psnr', 'ssim', 'flicker'):
            old_val, new_val = value(b, measure), value(r, measure)
            if old_val is not None and new_val is None:
                missing.append({**{k: r[k] for k in _KEY}, 'measure': measure, 'old': old_val, 'new': None})
                continue
            worse = None if None in (old_val, new_val) else _changed(measure, old_val, new_val)
            if worse is not None:
                changes.append({**{k: r[k] for k in _KEY}, 'measure': measure,
                                'old': old_val, 'new': new_val, 'worse': worse})
    for key, b in before.items():
        if key in after:
            continue
        part, sample, source = b.get('part'), b.get('sample'), b.get('source')
        job = (b.get('condition'), b.get('width'), b.get('height'))
        if part == 'speed' and job in ram_skipped_jobs:
            skipped_ram.add(job)
            missing.append({**{k: b.get(k) for k in _KEY}, 'measure': None, 'old': None, 'new': None,
                            'ram_skipped': True})
        elif part == 'speed' or sample in _BUILTIN_SAMPLES.get(part, ()) or (part, sample, source) in active:
            missing.append({**{k: b.get(k) for k in _KEY}, 'measure': None, 'old': None, 'new': None})
        else:
            skipped.add((part, sample, source))
    quality_worse = (any(c['worse'] and c['part'] != 'speed' for c in changes) or
                     any(m['part'] != 'speed' for m in missing))
    return {'matched': matched, 'changes': changes, 'missing': missing, 'extra': extra,
            'skipped_custom': sorted(skipped), 'skipped_ram': sorted(skipped_ram),
            'all_ram_skipped': all_ram_skipped, 'quality_worse': quality_worse}


# --- Files -------------------------------------------------------------------

def _load(path: Path) -> dict | None:
    try:
        report = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict):
        return None
    parts, rows = report.get('parts'), report.get('rows')
    if not (isinstance(parts, list) and all(isinstance(p, str) for p in parts)):
        return None
    if not (isinstance(rows, list) and all(isinstance(r, dict) for r in rows)):
        return None
    if 'moc' in report and not (isinstance(report['moc'], list) and all(isinstance(p, str) for p in report['moc'])):
        return None
    return report


def _made_time(report: dict) -> datetime | None:
    made = report.get('made')
    if not isinstance(made, str):
        return None
    try:
        return datetime.fromisoformat(made).astimezone()
    except (ValueError, OSError):
        return None


def _file_order(path: Path) -> tuple[str, int]:
    parts = path.stem.split('-')
    if len(parts) == 3 and parts[2].isdigit():
        return (f'{parts[0]}-{parts[1]}', int(parts[2]))
    return (path.stem, 1)


def baseline(folder: Path, part: str) -> tuple[Path, dict] | None:
    """The newest fixed baseline for one part, ordered by its 'made' timestamp."""
    if not folder.is_dir():
        return None
    best: tuple[datetime, tuple[str, int], Path, dict] | None = None
    for path in folder.glob('*.json'):
        report = _load(path)
        if not report or 'moc' not in report or part not in report['moc']:
            continue
        made = _made_time(report)
        if made is None:
            continue
        candidate = (made, _file_order(path), path, report)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return (best[2], best[3]) if best else None


def write(report: dict, folder: Path) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    name = stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    count = 1
    while (folder/f'{name}.json').exists():
        count += 1
        name = f'{stamp}-{count}'
    data, table = folder/f'{name}.json', folder/f'{name}.csv'
    data.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)+'\n', encoding='utf-8')
    with table.open('w', encoding='utf-8-sig', newline='') as handle:  # Excel needs the mark for Vietnamese
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(report['rows'])
    return data, table


def _revision() -> str | None:
    try:
        done = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout.strip() or None


# --- Command -----------------------------------------------------------------

def _number(value: float | None, digits: int = 2, sign: str = '') -> str:
    if value is None:
        return '—'
    return '∞' if math.isinf(value) else f'{value:{sign}.{digits}f}'.replace('.', ',')


def _print_quality(rows: list[dict]) -> None:
    part = None
    for g in summarize(rows):
        if g['part'] != part:
            part = g['part']
            print(f"\n{_TITLES[part]}\n{'lỗi giả lập':16} {'cỡ':>3} {'cách':12} {'mẫu':>4} {'PSNR':>7} {'so mốc':>7}"
                  f" {'tệ nhất':>8} {'SSIM':>7} {'tệ nhất':>8} {'nháy':>6}  mẫu tệ nhất (PSNR)")
        ours = g['method'] not in BASELINES
        psnr = math.inf if g.get('psnr_infinite') else g['psnr']
        print(f"{g['condition']:16} {'×'+str(g['scale']):>3} {g['method']:12} {g['n']:4d} {_number(psnr):>7}"
              f" {_number(g['gain'] if ours else None, sign='+'):>7} {_number(g['worst'] if ours else None, sign='+'):>8}"
              f" {_number(g['ssim'], 4):>7} {_number(g['worst_ssim'] if ours else None, 4, '+'):>8}"
              f" {_number(g['flicker']):>6}  {g['worst_sample'] if ours else 'mốc so sánh'}")


def _print_speed(rows: list[dict]) -> None:
    print(f"\n{_TITLES['speed']}\n{'việc':8} {'khung vào':>10} {'cách':12} {'ms':>8} {'FPS':>7} {'RAM MB':>7} {'GPU MB':>7}")
    for r in rows:
        line = f"{r['condition']:8} {str(r['width'])+'×'+str(r['height']):>10} "
        print(line+(r['note'] or f"{r['method']:12} {_number(r['ms'], 1):>8} {_number(r['fps']):>7}"
                                 f" {_number(r['ram_mb'], 0):>7} {_number(r['gpu_mb'], 0):>7}"))


def _where(item: dict) -> str:
    where = ' '.join(str(item[k]) for k in ('part', 'condition', 'sample', 'method') if item.get(k))
    scale = f" ×{item['scale']}" if item.get('scale') else ''
    size = f" {item['width']}×{item['height']}" if item.get('width') and item.get('height') else ''
    return f'{where}{scale}{size}'


def _print_comparison(result: dict, name: str, title: str = '') -> None:
    changes = result['changes']
    missing = [m for m in result['missing'] if not m.get('ram_skipped')]
    skipped = result['skipped_custom']
    skipped_ram = result.get('skipped_ram', [])
    extra = result.get('extra', [])
    label = f'{name} ({title})' if title else name
    if result['matched'] == 0:
        if result.get('all_ram_skipped'):
            sizes = ', '.join(f'{c} {w}×{h}' for c, w, h in skipped_ram)
            detail = f' ({sizes})' if sizes else ''
            print(f'\nSo với mốc {label}: chưa so được vì mọi cỡ đo tốc độ đều bị bỏ qua do thiếu RAM trống{detail}.')
        else:
            print(f'\nSo với mốc {label}: 0 số đo chung — không so được.')
            print('Không thể kết luận chất lượng ổn hay kém đi. Nếu bộ mẫu đã đổi, hãy chạy lại với --moc để lập mốc mới.')
    else:
        print(f"\nSo với mốc {label}: {result['matched']} số đo chung.")
        if not result['quality_worse']:
            print('Không có số đo chất lượng nào kém đi.')
    if missing:
        print(f'MẤT SỐ ĐO: {len(missing)}')
        for m in missing[:20]:
            if m['measure']:
                digits = {'ssim': 4, 'ms': 0, 'ram_mb': 0}.get(m['measure'], 2)
                print(f"  {_where(m)}: {m['measure']} {_number(m['old'], digits)} → —")
            else:
                print(f'  {_where(m)}: biến mất ở lần này')
        if len(missing) > 20:
            print(f'  … và {len(missing)-20} số đo bị mất nữa, xem trong tệp JSON.')
    if skipped_ram and not (result['matched'] == 0 and result.get('all_ram_skipped')):
        sizes = ', '.join(f'{c} {w}×{h}' for c, w, h in skipped_ram)
        print(f'Thông tin: bỏ qua {len(skipped_ram)} cỡ tốc độ vì thiếu RAM trống nên chưa so với mốc ({sizes}).')
    if skipped:
        names = ', '.join(sorted({sample for _, sample, _ in skipped if sample}))
        print(f'Thông tin: bỏ qua {len(skipped)} mẫu riêng có ở mốc nhưng không đưa vào lần này ({names}).')
    if extra:
        names = ', '.join(sorted({
            str(e['sample']) if e.get('sample') else f"{e.get('condition', '')} {e.get('width')}×{e.get('height')}"
            for e in extra
        }))
        print(f'Thông tin: {len(extra)} số đo mới chưa có ở mốc nên chưa được so ({names}).')
    for worse, heading in ((True, 'KÉM ĐI'), (False, 'Tốt lên')):
        found = [c for c in changes if c['worse'] is worse]
        if found:
            print(f'{heading}: {len(found)}')
        for c in found[:20]:
            digits = {'ssim': 4, 'ms': 0, 'ram_mb': 0}.get(c['measure'], 2)
            print(f"  {_where(c)}: {c['measure']} {_number(c['old'], digits)} → {_number(c['new'], digits)}")
        if len(found) > 20:
            print(f'  … và {len(found)-20} số đo nữa, xem trong tệp CSV.')
    if any(c['worse'] and c['measure'] == 'ms' for c in changes):
        print('Máy nóng hoặc đang bận cũng làm chậm tới gần hai lần. Hãy đóng bớt ứng dụng rồi đo lại trước khi kết luận.')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Đo phục hồi 1×, phóng ảnh, video, tốc độ và bộ nhớ trong một lần.')
    parser.add_argument('--only', default=','.join(PARTS), help='chỉ chạy các phần này, cách nhau bằng dấu phẩy')
    parser.add_argument('--photo', action='append', type=Path, default=[], help='thêm ảnh nét của bạn, hoặc cả thư mục')
    parser.add_argument('--video', action='append', type=Path, default=[], help='thêm video nét của bạn, hoặc cả thư mục')
    parser.add_argument('--out', type=Path, default=ROOT/'evaluation', help='nơi lưu JSON và CSV')
    parser.add_argument('--compare', type=Path, help='so với tệp JSON này thay vì mốc cố định')
    parser.add_argument('--moc', action='store_true', help='đặt các phần vừa đo làm mốc cố định mới')
    parser.add_argument('--speed-job', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.speed_job:
        job, w, h = args.speed_job
        print(_SPEED_TAG+json.dumps(measure_speed(job, int(w), int(h))))
        return 0
    parts = list(dict.fromkeys(name.strip() for name in args.only.split(',')))
    if any(name not in PARTS for name in parts):
        parser.error('--only chỉ nhận: '+', '.join(PARTS))
    if missing := [p for p in (*args.photo, *args.video) if not p.exists()]:
        parser.error(f'Không tìm thấy {missing[0]}')
    compare_report = _load(args.compare) if args.compare else None
    if args.compare and compare_report is None:
        parser.error(f'{args.compare} không phải tệp kết quả của lệnh này.')
    baselines = {part: ((args.compare, compare_report) if args.compare else baseline(args.out, part))
                 for part in parts}
    try:
        photos, videos = photo_samples(args.photo), _files(args.video, _VIDEOS)
    except ValueError as error:
        parser.error(str(error))

    from srlab.core.engine import gpu_name
    rows, errors, start = [], {}, time.perf_counter()
    with awake():
        for name in parts:
            print(f'Đang đo: {_TITLES[name]}…', flush=True)
            try:
                part_rows = PARTS[name](photos, videos)
            except Exception as error:
                errors[name] = f'{type(error).__name__}: {error}'
                print(f'Lỗi ở phần {_TITLES[name]}: {errors[name]}', file=sys.stderr, flush=True)
                continue
            rows += part_rows
            if name == 'speed':
                failed = [r['note'] for r in part_rows if r.get('note') and not r['note'].startswith('Bỏ qua:')]
                if failed:
                    errors[name] = failed[0] if len(failed) == 1 else f'{len(failed)} cỡ tốc độ bị lỗi ({failed[0]})'
    moc = []
    for part in parts:
        part_rows = [r for r in rows if r.get('part') == part]
        if part not in errors and any(_measured_row(r) for r in part_rows) and (args.moc or baselines[part] is None):
            moc.append(part)
    report = {'parts': parts, 'moc': moc, 'made': datetime.now().isoformat(timespec='microseconds'),
              'code': _revision(), 'gpu': gpu_name() or None, 'numpy': np.__version__, 'opencv': cv.__version__,
              'seconds': round(time.perf_counter()-start, 1), 'errors': errors,
              'summary': summarize(rows), 'rows': rows}
    files = write(report, args.out)
    _print_quality(rows)
    if speed := [r for r in rows if r['part'] == 'speed']:
        _print_speed(speed)
    for r in rows:
        if r['note'] and r['part'] != 'speed':
            print(f"{r['sample']} ×{r['scale']}: {r['note']}")
    uncomparable, any_quality_worse = False, False
    for part in parts:
        if part in errors:
            print(f"\n{_TITLES[part]}: phần này bị lỗi ({errors[part]}), không lập làm mốc.")
            continue
        part_rows = [r for r in rows if r.get('part') == part]
        ref = baselines[part]
        if ref is None:
            if part in moc:
                print(f"\nChưa có lần chạy trước làm mốc cho {_TITLES[part]}; lần này được lưu làm mốc.")
            else:
                print(f"\n{_TITLES[part]}: không có số đo nào nên không lưu làm mốc.")
            continue
        ref_path, ref_report = ref
        old_rows = [r for r in ref_report['rows'] if r.get('part') == part]
        active = {(r.get('part'), r.get('sample'), r.get('source')) for r in part_rows}
        if part in ('repair', 'enlarge'):
            active |= {(part, s.name, s.source) for s in photos if part in s.parts}
        result = compare(old_rows, part_rows, active_samples=active)
        _print_comparison(result, ref_path.stem, _TITLES[part])
        if result['matched'] == 0:
            if not result.get('all_ram_skipped'):
                uncomparable = True
        elif result['quality_worse']:
            any_quality_worse = True
    print(f"\nXong sau {report['seconds']:.0f} giây. Đã lưu:", *files, sep='\n  ')
    if errors or uncomparable:
        return 2
    return 1 if any_quality_worse else 0


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', errors='replace')
    sys.exit(main())
