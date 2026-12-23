"""Read and write video through the ffmpeg program bundled with imageio-ffmpeg.

Every clip passes one filter chain, so the pages and models always see upright,
square-pixel, constant-frame-rate SDR frames in RGB, whatever the phone stored.
"""
from __future__ import annotations

import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile

import imageio_ffmpeg
import numpy as np
from PIL import Image

MAX_FPS = 60
# Real containers only: playlist formats could point ffmpeg at other files.
_INPUT = ['-format_whitelist', 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,asf',
          '-protocol_whitelist', 'file,pipe']
# The default conversion rounds down and darkens every colour by about 1 level.
_EXACT = 'flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp'
_HDR = {'arib-std-b67': 'HLG', 'smpte2084': 'PQ'}


class VideoError(ValueError):
    """The clip cannot be read or written; the message is shown to the user."""


@dataclass(frozen=True)
class Clip:
    path: Path
    width: int      # after rotation, as shown on screen
    height: int
    fps: Fraction   # constant rate used for processing, at most MAX_FPS
    duration: float
    audio: bool
    hdr: str        # '', 'HLG' or 'PQ'
    chain: str      # ffmpeg filters that turn the file into plain RGB frames
    indexed: bool = False  # the container can jump to a time reliably

    def frames(self, length: float) -> int:
        return max(1, round(length*self.fps))


def _jump(indexed: bool, start: float) -> tuple[list, float]:
    """Input options for a quick jump near `start`, and the seconds left to skip.

    AVI, FLV and TS have no dependable index: ffmpeg can fail to jump, only warn,
    and carry on from the end of the file. Those are decoded from the beginning.
    """
    base = start-1 if indexed and start > 2 else 0
    return ['-ss', f'{base:.3f}'] if base else [], start-base


def _skip(seconds: float) -> str:
    return f'trim=start={seconds:.4f},setpts=PTS-{seconds:.4f}/TB,'


def _command(*args) -> list[str]:
    return [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostdin', '-y', *map(str, args)]


def _run(*args, timeout=120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(_command(*args), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise VideoError('Đọc video quá lâu. Hãy cắt ngắn video rồi thử lại.') from None


def _rate(text: str) -> Fraction:
    """'29.97' means 30000/1001: keep it exact, or sound and picture drift."""
    value = min(float(text), MAX_FPS)
    ntsc = Fraction(round(value*1.001)*1000, 1001)
    if abs(ntsc-Fraction(value)) < .006 and abs(value-round(value)) > .005:
        return ntsc
    return Fraction(value).limit_denominator(1000)


def _filters(stream: str, fps: Fraction) -> tuple[str, str]:
    hdr = next((name for key, name in _HDR.items() if key in stream), '')
    steps = [f'fps={fps.numerator}/{fps.denominator}:start_time=0']
    if hdr:  # phone HDR looks grey and flat unless mapped to normal range
        steps += ['zscale=t=linear:npl=203', 'format=gbrpf32le', 'zscale=p=bt709',
                  'tonemap=mobius:desat=0', 'zscale=t=bt709:m=bt709:r=tv', 'format=yuv444p']
    steps += ["scale='trunc(iw*max(sar,1)/2)*2':'trunc(ih/min(max(sar,0.01),1)/2)*2'"
              if re.search(r'\[SAR (?!1:1 )\d', stream) else 'crop=trunc(iw/2)*2:trunc(ih/2)*2', 'setsar=1']
    size = re.search(r', (\d{2,5})x(\d{2,5})', stream)
    tagged = re.search(r'bt709|bt601|smpte170m|bt470bg|bt2020', stream)
    hd = size and min(map(int, size.groups())) >= 720
    matrix = 'bt709' if hdr or hd and not tagged else 'auto'
    return ','.join([*steps, f'scale=in_color_matrix={matrix}:{_EXACT}', 'format=rgb24']), hdr


def probe(path: Path) -> Clip:
    text = _run(*_INPUT, '-i', path).stderr.decode('utf-8', 'replace')
    video = next((s for s in re.findall(r'Stream #0:\d+.*?: Video: .*', text)
                  if 'attached pic' not in s), '')
    length = re.search(r'Duration: (\d+):(\d+):([\d.]+)', text)
    rate = re.search(r'([\d.]+) fps', video) or re.search(r'([\d.]+) tbr', video)
    if not (video and rate and float(rate[1]) > 0):
        raise VideoError('Không đọc được video này. Hãy dùng MP4, MOV, MKV, WebM hoặc AVI.')
    if not length:
        raise VideoError('Video không ghi thời lượng nên chưa xử lý được. Hãy xuất lại thành MP4.')
    h, m, s = length.groups()
    fps = _rate(rate[1])
    chain, hdr = _filters(video, fps)
    first = _still(path, chain, 0)
    indexed = bool(re.search(r'Input #0, (mov|matroska)', text))
    sound = ': Audio: ' in text and _run(
        '-loglevel', 'error', *_INPUT, '-i', path, '-map', '0:a:0', '-t', '0.2', '-f', 'null', '-').returncode == 0
    return Clip(path, first.width, first.height, fps, int(h)*3600+int(m)*60+float(s), sound, hdr, chain,
                indexed)


def _still(path: Path, chain: str, at: float, indexed: bool = False) -> Image.Image:
    jump, rest = _jump(indexed, at)
    out = _run('-loglevel', 'error', *_INPUT, *jump, '-i', path, '-map', '0:v:0',
               '-vf', _skip(rest)+chain, '-frames:v', 1, '-c:v', 'bmp', '-f', 'image2pipe', '-')
    if not out.stdout:
        raise VideoError('Không giải mã được hình trong video này.')
    return Image.open(BytesIO(out.stdout)).convert('RGB')


def still_jpeg(clip: Clip, at: float, side: int = 1280) -> bytes:
    """One frame for browsers that cannot play the original codec."""
    last = max(0, clip.duration-2/float(clip.fps))
    image = _still(clip.path, clip.chain, min(max(at, 0), last), clip.indexed)
    image.thumbnail((side, side))
    handle = BytesIO()
    image.save(handle, 'JPEG', quality=90)
    return handle.getvalue()


@contextmanager
def _process(args, **pipes):
    """Run ffmpeg beside us; always reaped, killed if we leave early."""
    with TemporaryFile() as log:  # a pipe could fill up and block ffmpeg
        proc = subprocess.Popen(_command('-loglevel', 'error', *args), stderr=log, **pipes)
        proc.log = lambda: (log.seek(0), log.read())[1].decode('utf-8', 'replace').strip()[-400:]
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            for pipe in (proc.stdin, proc.stdout):
                try:
                    if pipe:
                        pipe.close()
                except OSError:
                    pass
            proc.wait()


def read_frames(clip: Clip, start: float, length: float):
    """Yield uint8 RGB frames of the chosen part at a constant frame rate."""
    size = clip.width*clip.height*3
    jump, rest = _jump(clip.indexed, start)
    args = [*_INPUT, *jump, '-i', clip.path, '-map', '0:v:0',
            '-vf', _skip(rest)+clip.chain, '-frames:v', clip.frames(length), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    with _process(args, stdout=subprocess.PIPE, bufsize=size) as proc:
        count = 0
        while len(data := proc.stdout.read(size)) == size:
            count += 1
            yield np.frombuffer(data, np.uint8).reshape(clip.height, clip.width, 3)
        if not count:
            raise VideoError('Không giải mã được đoạn đã chọn. Hãy chọn điểm bắt đầu khác.')


@contextmanager
def write_video(path: Path, width: int, height: int, fps: Fraction, crf: int = 17,
                sound: tuple[Clip, float, float] | None = None):
    """Yield write(rgb). H.264 + AAC MP4, playable in every current browser."""
    audio = []
    if sound and sound[0].audio:
        clip, start, length = sound
        jump, rest = _jump(clip.indexed, start)
        audio = [*_INPUT, *jump, '-i', clip.path]
        cut = f'atrim=start={rest:.4f}:end={rest+length:.4f},asetpts=PTS-{rest:.4f}/TB,aresample=async=1:first_pts=0'
    args = ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', f'{width}x{height}', '-framerate', fps,
            '-i', '-', *audio, '-map', '0:v', *(['-map', '1:a:0', '-af', cut, '-c:a', 'aac', '-b:a', '192k', '-ac', '2'] if audio else []),
            '-vf', f'scale=out_color_matrix=bt709:out_range=tv:{_EXACT},format=yuv420p,'
                   # Untagged small and HD clips get different colours in browsers.
                   'setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', crf, '-g', max(1, round(fps/2)),
            '-map_metadata', '-1', '-movflags', '+faststart', '-f', 'mp4', path]
    with _process(args, stdin=subprocess.PIPE) as proc:
        def write(rgb: np.ndarray) -> None:
            try:
                proc.stdin.write(np.ascontiguousarray(rgb).data)
            except OSError:
                raise RuntimeError('ffmpeg dừng khi ghi video: ' + proc.log()) from None
        yield write
        try:
            proc.stdin.close()
        except OSError:
            pass
        if proc.wait(timeout=300):
            raise RuntimeError('ffmpeg không ghi được video: ' + proc.log())
