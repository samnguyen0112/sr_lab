"""Video tab: file reading, frame model, temporal fusion, API and page wiring."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4
import re
import shutil
import subprocess
import sys
import time
import unittest

import cv2 as cv
import numpy as np

from srlab.bench.benchmark import _scores
from srlab.core import engine
from srlab.image.superres import _network, interpolate
from srlab.server.app import app
from srlab.server import video_api
from srlab.video import video_io
from srlab.video import video_sr

ROOT = Path(__file__).resolve().parents[1]
PHOTO = cv.cvtColor(cv.imdecode(np.fromfile(ROOT/'examples/nasa-astronaut.png', np.uint8), 1), cv.COLOR_BGR2RGB)


def ffmpeg(*args):
    subprocess.run(video_io._command('-loglevel', 'error', *args), check=True, capture_output=True)


def pan(n, h=64, w=96, x0=150, y0=60, step=2):
    return [np.ascontiguousarray(PHOTO[y0:y0+h, x0+step*i:x0+step*i+w]) for i in range(n)]


def noisy(frames, sigma=6, seed=1):
    r = np.random.default_rng(seed)
    return [np.uint8(np.clip(np.rint(f+r.normal(0, sigma, f.shape)), 0, 255)) for f in frames]


class ReadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.dir = Path(cls.temp.name)
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=30:d=1', '-f', 'lavfi', '-i', 'sine=f=440:d=1',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', cls.dir/'plain.mp4')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_upright_frames_and_sound(self):
        ffmpeg('-display_rotation:v:0', '90', '-i', self.dir/'plain.mp4', '-c', 'copy', self.dir/'turned.mp4')
        clip = video_io.probe(self.dir/'turned.mp4')
        self.assertEqual((clip.width, clip.height, clip.fps, clip.audio), (90, 160, 30, True))
        frames = list(video_io.read_frames(clip, .5, .4))
        self.assertEqual((len(frames), frames[0].shape), (12, (160, 90, 3)))

    def test_variable_rate_and_odd_size_become_regular(self):
        ffmpeg('-i', self.dir/'plain.mp4', '-vf', "select='not(eq(mod(n,5),2))',crop=151:89:exact=1,format=yuv444p",
               '-fps_mode', 'vfr', '-c:v', 'libx264', '-an', self.dir/'vfr.mp4')
        clip = video_io.probe(self.dir/'vfr.mp4')
        self.assertEqual((clip.width, clip.height, clip.audio), (150, 88, False))
        self.assertEqual(len(list(video_io.read_frames(clip, 0, .5))), clip.frames(.5))

    def test_every_container_starts_at_the_chosen_moment(self):
        # Frame n has luma 16+4n; the tone jumps from 300 to 900 Hz at 1 s.
        source = ['-f', 'lavfi', '-i', "color=black:s=160x96:r=25:d=2,geq=lum='16+4*N':cb=128:cr=128",
                  '-f', 'lavfi', '-i', "aevalsrc='0.5*sin(2*PI*t*(300+600*gte(t,1)))':d=2:s=44100"]
        for name, codec in (('a.avi', 'mpeg2video'), ('b.flv', 'libx264'), ('c.ts', 'libx264'), ('d.mp4', 'libx264')):
            quality = ['-q:v', '2'] if codec == 'mpeg2video' else ['-crf', '12']
            ffmpeg(*source, '-c:v', codec, *quality, '-pix_fmt', 'yuv420p', '-c:a', 'aac', self.dir/name)
            clip = video_io.probe(self.dir/name)
            for start, first in ((0, 0), (.1, 3), (1.2, 30)):
                with self.subTest(name=name, start=start):
                    frames = list(video_io.read_frames(clip, start, .4))
                    self.assertEqual(len(frames), 10)
                    self.assertLessEqual(abs(frames[0].mean()*219/255/4-first), 1.2)
                    self.assertLessEqual(abs(frames[-1].mean()*219/255/4-first-9), 1.2)
            for start, hertz in ((0, 300), (1.2, 900)):
                with self.subTest(name=name, sound=start):
                    out = self.dir/'sound.mp4'
                    with video_io.write_video(out, 160, 96, clip.fps, sound=(clip, start, .4)) as write:
                        for frame in video_io.read_frames(clip, start, .4):
                            write(frame)
                    raw = subprocess.run(video_io._command('-loglevel', 'error', '-i', out, '-f', 's16le', '-ac', '1',
                                                           '-ar', '8000', '-'), capture_output=True, check=True).stdout
                    wave = np.frombuffer(raw, '<i2')[800:2400].astype(float)
                    peak = np.abs(np.fft.rfft(wave*np.hanning(wave.size))).argmax()*8000/wave.size
                    self.assertLess(abs(peak-hertz), 12)

    def test_phone_hdr_is_mapped_to_normal_colours(self):
        # 75% grey encoded as HLG must come out near its SDR value, not washed out.
        ffmpeg('-f', 'lavfi', '-i', 'color=c=0xbfbfbf:s=160x90:r=30:d=0.2', '-vf',
               'format=gbrp,zscale=p=bt2020:t=arib-std-b67:m=bt2020nc:r=tv:pin=bt709:tin=bt709:min=gbr:rin=pc:npl=203,'
               'format=yuv420p10le', '-c:v', 'libx265', '-x265-params',
               'log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc', self.dir/'hdr.mov')
        clip = video_io.probe(self.dir/'hdr.mov')
        self.assertEqual(clip.hdr, 'HLG')
        self.assertLess(abs(float(next(video_io.read_frames(clip, 0, .1)).mean())-191), 14)

    def test_written_video_keeps_colours_and_tags(self):
        frame = np.zeros((64, 96, 3), np.uint8)
        frame[:, :48], frame[:, 48:] = (220, 30, 40), (30, 90, 210)
        path = self.dir/'written.mp4'
        with video_io.write_video(path, 96, 64, video_io._rate('29.97')) as write:
            for _ in range(6):
                write(frame)
        clip = video_io.probe(path)
        self.assertEqual(str(clip.fps), '30000/1001')
        self.assertIn('yuv420p(tv, bt709, progressive)', video_io._run('-i', path).stderr.decode())
        out = list(video_io.read_frames(clip, 0, .2))
        self.assertEqual(len(out), 6)
        self.assertLessEqual(int(np.abs(out[3][32, [20, 76]].astype(int)-frame[32, [20, 76]]).max()), 3)

    def test_playlists_and_junk_are_refused(self):
        (self.dir/'list.mp4').write_text("ffconcat version 1.0\nfile 'plain.mp4'\n")
        (self.dir/'hls.mp4').write_text('#EXTM3U\n#EXTINF:1,\nplain.mp4\n#EXT-X-ENDLIST\n')
        (self.dir/'junk.mp4').write_bytes(b'\0'*5000)
        for name in ('list.mp4', 'hls.mp4', 'junk.mp4'):
            with self.subTest(name), self.assertRaises(video_io.VideoError):
                video_io.probe(self.dir/name)

    def test_read_commands_restrict_ffmpeg_protocols(self):
        seen = []
        real_command = video_io._command

        def capture(*args):
            cmd = real_command(*args)
            seen.append(cmd)
            return cmd

        with patch.object(video_io, '_command', side_effect=capture):
            clip = video_io.probe(self.dir/'plain.mp4')
            list(video_io.read_frames(clip, 0, .1))
        read_cmds = [cmd for cmd in seen if '-i' in cmd]
        self.assertGreaterEqual(len(read_cmds), 3)
        for cmd in read_cmds:
            self.assertIn('-protocol_whitelist', cmd)
            idx = cmd.index('-protocol_whitelist')
            self.assertEqual(cmd[idx + 1], 'file,pipe')


class ModelTests(unittest.TestCase):
    def test_strength_zero_is_bicubic(self):
        net = video_sr.FrameNet(gpu=False)
        with patch.object(net, '_net', side_effect=AssertionError):
            out = net.upscale(pan(1)[0], 2, 0.)
        np.testing.assert_array_equal(out, interpolate(pan(1)[0], 2))

    def test_frames_match_the_photo_network(self):
        # Photos use 32-bit tiles, videos a 16-bit whole frame where a GPU exists.
        # Only photos are then matched to their input.
        frame = pan(1, 120, 160)[0]
        for scale in (2, 4):
            difference = np.abs(video_sr.FrameNet().upscale(frame, scale, 1.).astype(int)-_network(frame, scale, 1.))
            self.assertLess(float(difference[40:-40, 40:-40].mean()), .6)

    def test_a_frame_in_parts_equals_the_whole_frame(self):
        # Long side 1330 > _PART splits into 3 strips (1330 % 3 != 0, last strip shorter).
        big = np.pad(PHOTO, ((0, 1330-PHOTO.shape[0]), (0, 1330-PHOTO.shape[1]), (0, 0)), 'symmetric')
        frames = [
            ('landscape', np.ascontiguousarray(big[:96, :1330])),
            ('portrait', np.ascontiguousarray(big[:1330, :96])),
        ]
        runners = [('cpu', video_sr.FrameNet(gpu=False))]
        if engine.gpu_name():
            runners.append(('gpu', video_sr.FrameNet(gpu=True)))
        for kind, net in runners:
            for name, frame in frames:
                for scale in (2, 4):
                    with self.subTest(device=kind, orientation=name, scale=scale):
                        got = net.upscale(frame, scale, .5)
                        with patch.object(video_sr, '_PART', 10_000):
                            whole = net.upscale(frame, scale, .5)
                        diff = np.abs(got.astype(int)-whole.astype(int))
                        self.assertLessEqual(int(diff.max()), 1)
                        if kind == 'gpu':
                            self.assertLess(float((diff > 0).mean()), 1e-4)

    def test_all_parts_share_one_model(self):
        frame = np.zeros((96, 1330, 3), np.uint8)
        net = video_sr.FrameNet(gpu=False)
        shapes = []

        def fake(x):
            shapes.append(x.shape)
            return np.zeros((1, 48, x.shape[2], x.shape[3]), np.float32)

        with patch.object(net, '_net', side_effect=fake):
            out = net.upscale(frame, 2, .5)
        self.assertEqual(out.shape, (192, 2660, 3))
        self.assertEqual(len(shapes), 3)
        self.assertEqual(len(set(shapes)), 1)
        self.assertEqual(shapes[0], (1, 3, 96+2*video_sr._PAD, 448+2*video_sr._HALO))

    def test_small_frames_are_not_cut(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        net = video_sr.FrameNet(gpu=False)
        shapes = []

        def fake(x):
            shapes.append(x.shape)
            return np.zeros((1, 48, x.shape[2], x.shape[3]), np.float32)

        with patch.object(net, '_net', side_effect=fake):
            out = net.upscale(frame, 2, .5)
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertEqual(shapes, [(1, 3, 360+2*video_sr._PAD, 640+2*video_sr._PAD)])

    def test_the_longer_side_is_cut(self):
        frame = np.zeros((1330, 360, 3), np.uint8)
        net = video_sr.FrameNet(gpu=False)
        shapes = []

        def fake(x):
            shapes.append(x.shape)
            return np.zeros((1, 48, x.shape[2], x.shape[3]), np.float32)

        with patch.object(net, '_net', side_effect=fake):
            out = net.upscale(frame, 2, .5)
        self.assertEqual(out.shape, (2660, 720, 3))
        self.assertEqual(len(shapes), 3)
        self.assertEqual(len(set(shapes)), 1)
        self.assertEqual(shapes[0][3], 360+2*video_sr._PAD)
        self.assertLess(shapes[0][2], 1330+2*video_sr._PAD)


class FusionTests(unittest.TestCase):
    @staticmethod
    def pairs(frames):
        return [(f, interpolate(f, 2)) for f in frames]

    def test_every_frame_comes_out_once_and_in_order(self):
        for n in range(1, 8):
            frames = [np.full((48, 64, 3), 35*i, np.uint8) for i in range(n)]
            out = list(video_sr.fuse(self.pairs(frames), 2))
            self.assertEqual([int(f[40, 40, 0]) for f in out], [35*i for i in range(n)])

    def test_aligned_average_removes_noise_from_a_moving_scene(self):
        clean = pan(7, 96, 128)
        low = noisy(clean)
        out = list(video_sr.fuse(self.pairs(low), 2))
        gain = [_scores(interpolate(c, 2), o, 8)['psnr']-_scores(interpolate(c, 2), interpolate(n, 2), 8)['psnr']
                for c, n, o in zip(clean, low, out)]
        self.assertGreater(min(gain), 1.5)

    def test_scene_cut_leaves_no_ghost(self):
        first = pan(4, 96, 128)
        second = [255-f[::-1] for f in pan(4, 96, 128, x0=300, y0=300)]
        frames = [np.ascontiguousarray(f) for f in first+second]
        out = list(video_sr.fuse(self.pairs(frames), 2))
        for i in (3, 4):
            self.assertLess(float(np.abs(out[i].astype(int)-interpolate(frames[i], 2)).mean()), 1.5)

    def test_faint_line_survives_next_to_fast_motion(self):
        # A smooth surface gives the alignment nothing to hold on to, so it follows the surroundings.
        for drift in (0, 10):
            frames = pan(7, 120, 200, step=12)
            for i, f in enumerate(frames):
                x = 100+(i-3)*drift
                f[40:80] = 180
                f[40:80, x-2:x+2] = 170
            out = list(video_sr.fuse(self.pairs(frames), 2))[3][96:144].astype(float)
            self.assertGreater(out[:, 180:190].mean()-out[:, 198:202].mean(), 7)

    def test_bicubic_never_loads_the_network(self):
        with patch.object(video_sr, 'FrameNet', side_effect=AssertionError):
            out = list(video_sr.upscale_clip(pan(3), 2, ['vsr_bicubic'], .5))
        self.assertEqual([m for m, _ in out], ['vsr_bicubic']*3)

    def test_methods_share_the_network_and_keep_their_order(self):
        net = video_sr.FrameNet(gpu=False)
        with patch.object(net, 'upscale', wraps=net.upscale) as calls:
            out = list(video_sr.upscale_clip(pan(5), 2, video_sr.VIDEO_METHODS, .5, net))
        self.assertEqual(calls.call_count, 5)
        for method in video_sr.VIDEO_METHODS:
            self.assertEqual([f.shape for m, f in out if m == method], [(128, 192, 3)]*5)
        with self.assertRaises(ValueError):
            list(video_sr.upscale_clip(pan(1), 2, ['nope'], .5, net))


class EstimateTests(unittest.TestCase):
    # Width, height, factor, methods, GPU, frames, seconds: runs on a Core Ultra 7 155H with Intel Arc.
    # The same run varies by about 25% there, depending on how warm the laptop is.
    RUNS = [(320, 180, 2, 'fusion', True, 110, 6.8), (640, 360, 2, 'fusion', True, 60, 12.3),
            (1280, 720, 2, 'fusion', True, 40, 34.3), (1280, 720, 2, 'fusion', True, 30, 32.6),
            (1920, 1080, 2, 'fusion', True, 25, 56.8), (480, 270, 4, 'fusion', True, 40, 10.2),
            (960, 540, 4, 'fusion', True, 30, 32.7), (1280, 720, 2, 'frame', True, 30, 21.6),
            (480, 270, 4, 'frame', True, 40, 7.5), (640, 360, 2, 'fusion frame bicubic', True, 40, 9.2),
            (320, 180, 2, 'fusion', False, 30, 6.7), (640, 360, 2, 'fusion', False, 12, 10.5),
            (1280, 720, 2, 'bicubic', True, 110, 3.2), (640, 360, 2, 'bicubic', True, 110, 1.0),
            (1280, 720, 1, 'deflicker', True, 110, 3.3), (1920, 1080, 1, 'deflicker', True, 60, 4.1)]

    def test_estimate_is_close_to_measured_runs(self):
        for w, h, scale, methods, gpu, frames, seconds in self.RUNS:
            clip = SimpleNamespace(width=w, height=h)
            methods = [m if m == 'deflicker' else 'vsr_'+m for m in methods.split()]
            guess = video_api.estimate(clip, frames, scale, methods, gpu, 'deflicker' in methods)
            with self.subTest(size=(w, h), scale=scale, methods=methods, gpu=gpu):
                self.assertLess(abs(guess-seconds), max(2, .25*seconds))

    def test_page_gets_every_number_it_uses(self):
        script = (ROOT/'web/video.js').read_text(encoding='utf-8')
        body = script[script.index('function estimate()'):script.index('const vTooBig')]
        used = set(re.findall(r'\bi\.(\w+)', body))
        self.assertEqual(used, {'frame', 'write', 'light', 'fuse', 'start', 'net', 'mix', 'speed'})
        self.assertLessEqual(used, set(app.test_client().get('/api/video/info').json))


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = patch.object(engine, 'gpu_name', return_value='')
        cls.cpu.start()
        cls.client = app.test_client()
        cls.temp = TemporaryDirectory()
        path = Path(cls.temp.name)/'clip.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=96x64:r=12:d=2', '-f', 'lavfi', '-i', 'sine=f=440:d=2',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', path)
        cls.data = path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.cpu.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.clip = self.open(self.data).json

    @classmethod
    def open(cls, data, name='clip.mp4'):
        return cls.client.post('/api/video/open', data={'video': (BytesIO(data), name)})

    def start(self, path='run', **values):
        job = uuid4().hex
        form = {'id': self.clip['id'], 'job': job, 'scale': '2', 'length': '.5', **values}
        return job, self.client.post('/api/video/'+path, data=form)

    def wait(self, job, seconds=30):
        end = time.time()+seconds
        while time.time() < end:
            status = self.client.get('/api/video/job/'+job).json
            if status['state'] != 'running':
                return status
            time.sleep(.03)
        self.fail('job did not finish')

    def test_open_ignores_the_file_name(self):
        r = self.open(self.data, '../../evil.mp4')
        self.assertEqual(r.status_code, 200)
        self.assertEqual({k: r.json[k] for k in ('width', 'height', 'fps', 'audio')},
                         {'width': 96, 'height': 64, 'fps': 12., 'audio': True})
        self.assertEqual(video_api._clips[r.json['id']].clip.path.name, 'input')

    def test_only_recent_clips_are_kept(self):
        folder = video_api._clips[self.clip['id']].folder
        others = []
        for _ in range(video_api._KEEP_CLIPS):
            others.append(self.open(self.data).json['id'])
            self.client.get(f"/api/video/clip/{self.clip['id']}/frame")
        self.assertTrue(folder.exists())
        self.assertNotIn(others[0], video_api._clips)
        self.assertLessEqual(len(video_api._clips), video_api._KEEP_CLIPS)

    def test_run_returns_synchronised_files_with_sound(self):
        job, r = self.start(start='.5', methods='vsr_fusion,vsr_bicubic')
        self.assertEqual(r.status_code, 202)
        status = self.wait(job)
        self.assertEqual(status['state'], 'done', status['error'])
        self.assertEqual({k: status['result'][k] for k in ('width', 'height', 'frames', 'device')},
                         {'width': 192, 'height': 128, 'frames': 6, 'device': 'CPU'})
        sizes = {'original': (96, 64), 'vsr_fusion': (192, 128), 'vsr_bicubic': (192, 128)}
        for name, size in sizes.items():
            r = self.client.get(f'/api/video/job/{job}/{name}.mp4')
            self.assertEqual((r.status_code, r.mimetype), (200, 'video/mp4'))
            path = Path(self.temp.name)/f'{name}.mp4'
            path.write_bytes(r.data)
            r.close()
            clip = video_io.probe(path)
            self.assertEqual(((clip.width, clip.height), clip.audio), (size, True))
            self.assertEqual(len(list(video_io.read_frames(clip, 0, 1))), 6)
        self.assertEqual(self.client.get(f'/api/video/job/{job}/vsr_frame.mp4').status_code, 404)

    def test_flicker_removal_keeps_the_size_or_runs_before_enlarging(self):
        for scale, name, size in (('1', 'deflicker', (96, 64)), ('2', 'vsr_bicubic', (192, 128))):
            with self.subTest(scale=scale), patch.object(video_api, 'measure', wraps=video_api.measure) as light:
                job, r = self.start(scale=scale, deflicker='1', methods='vsr_bicubic')
                self.assertEqual(r.status_code, 202)
                status = self.wait(job)
                self.assertEqual(status['state'], 'done', status['error'])
                self.assertEqual(light.call_count, 1)
                self.assertEqual([i['method'] for i in status['result']['items']], [name])
                self.assertEqual((status['result']['width'], status['result']['height']), size)
                self.assertIsInstance(status['result']['flicker'], float)
                r = self.client.get(f'/api/video/job/{job}/{name}.mp4')
                self.assertEqual(r.status_code, 200)
                r.close()
        with patch.object(video_api, 'measure', side_effect=AssertionError):
            job, _ = self.start(methods='vsr_bicubic')
            self.assertIsNone(self.wait(job)['result']['flicker'])

    def test_a_clip_longer_than_20_seconds_runs_whole(self):
        path = Path(self.temp.name)/'long.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=96x64:r=12:d=31', '-f', 'lavfi', '-i', 'sine=f=440:d=31',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', path)
        clip = self.open(path.read_bytes()).json
        job, r = self.start(id=clip['id'], length='600', methods='vsr_bicubic', deflicker='1')
        self.assertEqual(r.status_code, 202, r.json)
        status = self.wait(job, 60)
        self.assertEqual(status['state'], 'done', status['error'])
        self.assertEqual(status['result']['frames'], 31*12)
        done = video_io.probe(video_api._jobs[job].folder/'vsr_bicubic.mp4')
        self.assertAlmostEqual(done.duration, 31, delta=.1)
        self.assertTrue(done.audio)

    def test_both_passes_report_progress(self):
        seen = set()

        def watch(real):
            def run(*args):
                real(*args)
                seen.add((video_api.current_stage(job), video_api.progress(job)))
            return run
        with patch.object(video_api, 'step', watch(video_api.step)):
            with video_api.WORK:  # the job waits until its id is known here
                job, _ = self.start(scale='1', deflicker='1')
            self.assertEqual(self.wait(job)['state'], 'done')
        self.assertLessEqual({((1, 2), (3, 6)), ((2, 2), (3, 6))}, seen)
        self.assertEqual({'stage', 'stages'} & set(self.client.get('/api/video/job/'+job).json), {'stage', 'stages'})

    def test_only_the_newest_result_stays_on_disk(self):
        folders = []
        for _ in range(2):
            job, _ = self.start(methods='vsr_bicubic')
            self.assertEqual(self.wait(job)['state'], 'done')
            folders.append(video_api._jobs[job].folder)
        self.assertEqual([f.exists() for f in folders], [False, True])
        # Neither a measurement nor a stopped run takes away what the page is showing.
        with patch.object(video_api, 'benchmark_video', return_value={}):
            other, _ = self.start('benchmark')
            self.wait(other)
        with video_api.WORK:
            other, _ = self.start()
            self.client.post('/api/cancel', data={'job': other})
        self.assertEqual(self.wait(other)['state'], 'cancelled')
        r = self.client.get(f'/api/video/job/{job}/vsr_bicubic.mp4', headers={'Range': 'bytes=10-19'})
        self.assertEqual((r.status_code, len(r.data)), (206, 10))
        self.assertNotIn('Content-Disposition', r.headers)
        r.close()

    @unittest.skipUnless(sys.platform == 'win32', 'relies on how Windows locks open files')
    def test_folders_of_a_closed_server_are_cleared_but_not_of_a_running_one(self):
        with TemporaryDirectory() as temp:
            closed, running, unmarked = (Path(temp)/(video_api._PREFIX+n) for n in ('closed', 'running', 'unmarked'))
            for folder in (closed, running, unmarked):
                folder.mkdir()
                (folder/'long.mp4').write_bytes(b'x')
            (closed/video_api._MARK).touch()
            with open(running/video_api._MARK, 'w'), patch.object(video_api.tempfile, 'tempdir', temp), \
                    patch.object(video_api, '_root', None), patch.object(video_api.atexit, 'register') as at_exit:
                own = video_api._workspace()
                self.assertEqual(set(Path(temp).iterdir()), {running, unmarked, own})
                self.assertTrue((running/'long.mp4').exists())
                self.assertFalse(video_api._abandoned(own))
                at_exit.call_args.args[0]()
                self.assertFalse(own.exists())

    def test_a_full_disk_is_noticed_before_and_during_a_run(self):
        disk = shutil.disk_usage(self.temp.name)
        low = disk._replace(free=video_api._SPARE+1000)
        with patch.object(video_api.shutil, 'disk_usage', return_value=low):
            _, r = self.start()
        self.assertEqual(r.status_code, 400)
        self.assertIn('GB trống', r.json['error'])
        with patch.object(video_api.shutil, 'disk_usage', side_effect=[disk, disk._replace(free=1000)]):
            job, r = self.start()
            self.assertEqual(r.status_code, 202)
            status = self.wait(job)
        self.assertEqual(status['state'], 'error')
        self.assertIn('đã dừng', status['error'])
        self.assertFalse(video_api._jobs[job].folder.exists())

    def test_stop_cleans_up_and_a_second_job_is_refused(self):
        gate = video_api.WORK
        with gate:  # hold the job at its start
            job, r = self.start()
            self.assertEqual(r.status_code, 202)
            _, second = self.start()
            self.assertEqual(second.status_code, 400)
            self.client.post('/api/cancel', data={'job': job})
        self.assertEqual(self.wait(job)['state'], 'cancelled')
        self.assertFalse(video_api._jobs[job].folder.exists())
        job, _ = self.start()
        self.assertEqual(self.wait(job)['state'], 'done')

    def test_bad_requests_explain_themselves(self):
        cases = [{'scale': '3'}, {'scale': '1'}, {'strength': '2'}, {'strength': 'nan'}, {'length': '601'}, {'start': '9'},
                 {'methods': 'learned'}, {'id': 'missing'}, {'job': '../x'}]
        for values in cases:
            with self.subTest(values):
                _, r = self.start(**values)
                self.assertEqual(r.status_code, 400)
                self.assertTrue(r.json['error'])
        self.assertEqual(self.open(b'not a video').status_code, 400)
        self.assertEqual(self.client.get('/api/video/job/nope').status_code, 404)
        r = self.client.post('/api/video/run', data={}, headers={'Origin': 'https://evil.example'})
        self.assertEqual(r.status_code, 403)

    def test_output_above_4k_is_refused(self):
        big = video_api.Clip(Path('x'), 1922, 1080, 30, 5., False, '', '')
        with patch.dict(video_api._clips, {'big': video_api.Opened(big, Path('x'))}):
            _, r = self.start(id='big')
        self.assertEqual(r.status_code, 400)
        self.assertIn('4K', r.json['error'])

    def test_photo_limit_does_not_apply_to_videos(self):
        with patch.dict(app.config, MAX_CONTENT_LENGTH=1000):
            self.assertEqual(self.open(self.data).status_code, 200)
            r = self.client.post('/api/restore', data={'image': (BytesIO(self.data), 'a.png')})
        self.assertEqual(r.status_code, 413)

    def test_still_frame_for_unplayable_codecs(self):
        r = self.client.get(f"/api/video/clip/{self.clip['id']}/frame?t=99")
        image = cv.imdecode(np.frombuffer(r.data, np.uint8), 1)
        self.assertEqual((r.mimetype, image.shape), ('image/jpeg', (64, 96, 3)))

    def test_benchmark_of_flicker_removal(self):
        sample = self.client.post('/api/video/sample', data={'flicker': '1'}).json
        job, _ = self.start('benchmark', id=sample['id'], scale='1')
        status = self.wait(job)
        self.assertEqual(status['state'], 'done', status['error'])
        before, after = status['result']['items']
        self.assertEqual((before['method'], after['method']), ('original', 'deflicker'))
        self.assertGreater(after['psnr'], before['psnr']+4)
        self.assertLess(after['flicker'], .5*before['flicker'])

    def test_benchmark_on_the_sample(self):
        sample = self.client.post('/api/video/sample').json
        with patch.object(video_api, 'benchmark_video', wraps=video_api.benchmark_video) as run, \
                patch('srlab.bench.video_bench.FRAMES', 8):
            job, _ = self.start('benchmark', id=sample['id'], strength='.5')
            status = self.wait(job)
        self.assertEqual(status['state'], 'done', status['error'])
        self.assertEqual(run.call_args.args[0].path.name, 'sample-clean.mp4')
        rows = {i['method']: i for i in status['result']['items']}
        self.assertEqual(list(rows), ['vsr_bicubic', 'vsr_frame', 'vsr_fusion'])
        self.assertGreater(rows['vsr_frame']['psnr'], rows['vsr_bicubic']['psnr'])
        self.assertLess(rows['vsr_fusion']['flicker'], .9*rows['vsr_frame']['flicker'])


class PageTests(unittest.TestCase):
    def test_script_and_markup_agree(self):
        client = app.test_client()
        page = client.get('/').get_data(as_text=True)
        r = client.get('/video.js')
        script = r.get_data(as_text=True)
        r.close()
        ids = re.findall(r'\bid="(\w+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertLessEqual(set(re.findall(r'\$\("(\w+)"\)', script)), set(ids))
        self.assertEqual(set(re.findall(r'^ (vsr_\w+):', script, re.M)), set(video_sr.VIDEO_METHODS))


if __name__ == '__main__':
    unittest.main()
