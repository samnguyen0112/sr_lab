"""Run: python -m unittest discover -s tests -p test_evaluate_all.py"""
import csv
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import evaluate_all as ev
from benchmark import _scores
from superres import interpolate
from video_bench import make_sample
from video_io import probe, read_frames, write_video


def row(**changes):
    """One measurement as evaluate_all stores it."""
    base = dict.fromkeys(ev.COLUMNS)
    base.update(part='enlarge', sample='a', source='1234', condition='sr_clean', scale=2, method='sr_ai',
                strength=.55, width=64, height=64, psnr=30., psnr_infinite=False, ssim=.9, ms=100.)
    return {**base, **changes}


def quiet(*args):
    """Run the command; return its exit code and what it printed."""
    out = io.StringIO()
    with redirect_stdout(out):
        code = ev.main(list(args))
    return code, out.getvalue()


class SampleTests(unittest.TestCase):
    def test_built_in_samples_are_the_same_every_time(self):
        first, second = ev.photo_samples(), ev.photo_samples()
        self.assertEqual([s.name for s in first], ['portrait', 'detail', 'photo', 'chart', 'night'])
        for a, b in zip(first, second):
            self.assertEqual((a.name, a.source), (b.name, b.source))
            np.testing.assert_array_equal(a.rgb, b.rgb)

    def test_night_sample_has_small_lights_on_black(self):
        y = cv.cvtColor(ev.night(), cv.COLOR_RGB2GRAY)
        self.assertLess(np.median(y), 30)
        count, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(y > 120))
        small = (stats[1:, cv.CC_STAT_AREA] <= 9).sum()
        self.assertGreater(small, 40)

    def test_own_photo_is_cut_and_never_resized(self):
        photo = np.random.default_rng(1).integers(0, 256, (700, 900, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'của tôi.png'
            cv.imencode('.png', photo[..., ::-1])[1].tofile(path)
            with patch.object(cv, 'resize', side_effect=AssertionError('resized')):
                own = ev.photo_samples([Path(folder)])[-1]
        self.assertEqual(own.name, 'của tôi.png')
        side = ev.PHOTO_SIDE
        y, x = (700-side)//2, (900-side)//2
        np.testing.assert_array_equal(own.rgb, photo[y:y+side, x:x+side])

    def test_photo_too_small_to_measure_is_named_before_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'be.png'
            cv.imencode('.png', np.zeros((31, 200, 3), np.uint8))[1].tofile(path)
            with self.assertRaisesRegex(ValueError, 'be.png'):
                ev.photo_samples([path])

    def test_unreadable_photo_is_named_in_the_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'hong.jpg'
            path.write_bytes(b'not a photo')
            with self.assertRaisesRegex(ValueError, 'hong.jpg'):
                ev.photo_samples([path])


class QualityTests(unittest.TestCase):
    def test_paper_psnr_matches_limited_range_luma(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 256, (64, 64, 3), np.uint8)
        b = np.uint8(np.clip(a+rng.normal(0, 6, a.shape), 0, 255))
        ya, yb = (16+219/255*(x@np.array([.299, .587, .114])) for x in (a, b))
        want = 10*math.log10(255**2/np.mean((ya-yb)[8:-8, 8:-8]**2))
        self.assertAlmostEqual(ev.paper_psnr(_scores(a, b, 8)['psnr']), want, places=6)
        self.assertIsNone(ev.paper_psnr(None))

    def test_repair_rows_hold_the_damaged_copy_and_every_method(self):
        sample = ev.Sample('flat', 'abcd', ev.night()[:64, :64])
        rows = ev.repair_rows([sample], methods=('same', 'black'),
                              run=lambda rgb, method, *_: rgb if method == 'same' else np.zeros_like(rgb))
        mild = [r for r in rows if r['condition'] == 'phone_mild']
        self.assertEqual([r['method'] for r in mild], ['input', 'same', 'black']*2)  # two noise seeds
        self.assertEqual(mild[0]['psnr'], mild[1]['psnr'])
        self.assertLess(mild[2]['psnr'], mild[0]['psnr'])
        self.assertEqual({(r['part'], r['scale'], r['source']) for r in rows}, {('repair', 1, 'abcd')})
        self.assertTrue(all(set(r) == set(ev.COLUMNS) for r in rows))

    def test_enlarge_rows_cover_both_sizes_and_conditions(self):
        sample = ev.Sample('night', 'abcd', ev.night()[:128, :128])
        rows = ev.enlarge_rows([sample], methods=('sr_bicubic', 'sr_lanczos'),
                               run=lambda low, scale, method, strength: interpolate(low, scale, method))
        self.assertEqual({(r['condition'], r['scale'], r['method']) for r in rows},
                         {(c, s, m) for c in ('sr_clean', 'sr_phone') for s in (2, 4)
                          for m in ('sr_bicubic', 'sr_lanczos')})
        self.assertTrue(all(set(r) == set(ev.COLUMNS) and r['ssim'] is not None for r in rows))

    def test_a_photo_too_small_to_shrink_is_left_out(self):
        tiny = ev.Sample('tiny', 'abcd', np.zeros((40, 40, 3), np.uint8))
        rows = ev.enlarge_rows([tiny], methods=('sr_bicubic',),
                               run=lambda low, scale, method, strength: interpolate(low, scale, method))
        self.assertEqual({r['scale'] for r in rows}, {2})


class SummaryTests(unittest.TestCase):
    def test_mean_and_worst_case_name_the_sample_that_lost(self):
        rows = [row(sample=s, method='sr_bicubic', psnr=30.) for s in 'abc']
        rows += [row(sample=s, psnr=p) for s, p in (('a', 32.), ('b', 33.), ('c', 28.))]
        ai = next(g for g in ev.summarize(rows) if g['method'] == 'sr_ai')
        self.assertEqual(ai['n'], 3)
        self.assertAlmostEqual(ai['gain'], 1.)
        self.assertEqual((ai['worst'], ai['worst_sample']), (-2., 'c'))

    def test_clean_input_has_no_gain_but_keeps_its_worst_ssim(self):
        rows = []
        for sample, ssim in (('a', .99), ('b', .90)):
            rows += [row(part='repair', condition='clean', scale=1, sample=sample, method='input',
                         psnr=None, psnr_infinite=True, ssim=1.),
                     row(part='repair', condition='clean', scale=1, sample=sample, method='learned', ssim=ssim)]
        group = next(g for g in ev.summarize(rows) if g['method'] == 'learned')
        self.assertIsNone(group['gain'])
        self.assertAlmostEqual(group['worst_ssim'], -.1)
        self.assertEqual(group['worst_sample'], 'b')


class CompareTests(unittest.TestCase):
    def verdict(self, old, new):
        return [(c['measure'], c['worse']) for c in ev.compare([row(**old)], [row(**new)])['changes']]

    def test_real_drops_and_gains_are_reported(self):
        self.assertEqual(self.verdict({}, {'psnr': 29.8}), [('psnr', True)])
        self.assertEqual(self.verdict({}, {'psnr': 30.5}), [('psnr', False)])
        self.assertEqual(self.verdict({}, {'ssim': .89}), [('ssim', True)])
        self.assertEqual(self.verdict({'flicker': 1.}, {'flicker': 1.2}), [('flicker', True)])

    def test_rounding_and_normal_timing_noise_are_not(self):
        self.assertEqual(self.verdict({}, {'psnr': 29.95, 'ssim': .899}), [])
        self.assertEqual(self.verdict({'part': 'speed', 'ms': 100., 'ram_mb': 500.},
                                      {'part': 'speed', 'ms': 120., 'ram_mb': 540.}), [])

    def test_swings_seen_between_runs_of_the_same_code_are_not_reported(self):
        for old, new in ((58., 79.), (.5, .3), (.3, 1.)):
            self.assertEqual(self.verdict({'part': 'speed', 'ms': old}, {'part': 'speed', 'ms': new}), [])

    def test_slower_or_hungrier_is_reported_only_from_the_speed_part(self):
        slow = {'ms': 200., 'ram_mb': 900.}
        self.assertEqual(self.verdict({'part': 'speed', 'ms': 100., 'ram_mb': 500.}, {'part': 'speed', **slow}),
                         [('ms', True), ('ram_mb', True)])
        self.assertEqual(self.verdict({'ms': 100.}, {'ms': 200.}), [])

    def test_losing_an_exact_match_is_worse(self):
        self.assertEqual(self.verdict({'psnr': None, 'psnr_infinite': True}, {'psnr': 60.}), [('psnr', True)])

    def test_another_picture_with_the_same_name_is_not_compared(self):
        got = ev.compare([row(source='1111')], [row(source='2222', psnr=10.)])
        self.assertEqual((got['matched'], got['changes']), (0, []))

    def test_only_quality_decides_the_exit_code(self):
        slower = ev.compare([row(part='speed', ms=100.)], [row(part='speed', ms=300.)])
        self.assertFalse(slower['quality_worse'])
        self.assertTrue(ev.compare([row()], [row(psnr=20.)])['quality_worse'])


class HistoryTests(unittest.TestCase):
    def save(self, folder, name, parts):
        (Path(folder)/f'{name}.json').write_text(json.dumps({'parts': parts, 'rows': []}), encoding='utf-8')

    def test_previous_run_must_cover_the_same_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(ev.previous(Path(folder), ['repair']))
            self.save(folder, '20260101-000000', ['repair', 'speed'])
            self.save(folder, '20260102-000000', ['speed'])
            (Path(folder)/'20260103-000000.json').write_text('{broken', encoding='utf-8')
            (Path(folder)/'20260104-000000.json').write_text('[]', encoding='utf-8')
            self.assertEqual(ev.previous(Path(folder), ['repair']).stem, '20260101-000000')
            self.assertEqual(ev.previous(Path(folder), ['speed']).stem, '20260102-000000')

    def test_files_hold_every_row(self):
        report = {'parts': ['enlarge'], 'rows': [row(), row(sample='ảnh, đêm', psnr=None, psnr_infinite=True)]}
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'new'
            data, table = ev.write(report, target)
            self.assertEqual(json.loads(data.read_text(encoding='utf-8')), report)
            self.assertTrue(table.read_bytes().startswith(b'\xef\xbb\xbf'))  # Excel needs it for Vietnamese
            with table.open(encoding='utf-8-sig', newline='') as handle:
                lines = list(csv.DictReader(handle))
        self.assertEqual([line['sample'] for line in lines], ['a', 'ảnh, đêm'])
        self.assertEqual(list(lines[0]), list(ev.COLUMNS))


class SpeedTests(unittest.TestCase):
    def test_a_size_that_does_not_fit_in_memory_is_skipped(self):
        with patch.object(ev, 'free_mb', return_value=300.), \
                patch.object(ev.subprocess, 'run', side_effect=AssertionError('started')):
            rows = ev.speed_rows(jobs=(('video', 1920, 1080),))
        self.assertEqual(len(rows), 1)
        self.assertIn('RAM', rows[0]['note'])
        self.assertIsNone(rows[0]['ms'])

    def test_a_job_that_dies_leaves_a_note_and_the_rest_still_runs(self):
        dead = ev.subprocess.CompletedProcess([], 1, '', 'Traceback\nMemoryError: too big')
        with patch.object(ev, 'free_mb', return_value=1e6), patch.object(ev.subprocess, 'run', return_value=dead):
            rows = ev.speed_rows(jobs=(('repair', 64, 64), ('enlarge', 64, 64)))
        self.assertEqual([r['method'] for r in rows], ['repair', 'enlarge'])
        self.assertTrue(all('MemoryError: too big' in r['note'] for r in rows))

    def test_a_real_small_clip_reports_speed_and_memory(self):
        rows = ev.speed_rows(jobs=(('video', 96, 64),))
        self.assertEqual([r['method'] for r in rows], ['vsr_bicubic', 'vsr_frame', 'vsr_fusion'])
        for r in rows:
            self.assertAlmostEqual(r['fps'], 1000/r['ms'], delta=.02*r['fps'])
            self.assertEqual((r['part'], r['scale'], r['width'], r['height'], r['note']), ('speed', 2, 96, 64, None))
        if ev.sys.platform == 'win32':
            memory = [r['ram_mb'] for r in rows]
            self.assertGreater(memory[0], 30)
            self.assertEqual(memory, sorted(memory))


class CommandTests(unittest.TestCase):
    def test_second_run_is_compared_with_the_first(self):
        same = [row(method='sr_bicubic'), row()]
        worse = [row(method='sr_bicubic'), row(psnr=20.)]
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in same]):
            code, text = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 0)
            self.assertIn('Chưa có lần chạy trước', text)
            code, text = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 0)
            self.assertIn('Không có số đo chất lượng nào kém đi', text)
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in worse]):
                code, text = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 1)
            self.assertIn('30,00 → 20,00', text)
            self.assertEqual(len(list(Path(folder).glob('*.json'))), 3)
            self.assertEqual(len(list(Path(folder).glob('*.csv'))), 3)

    def test_a_slower_run_is_blamed_on_the_machine_first(self):
        with tempfile.TemporaryDirectory() as folder:
            for ms, warned in ((100., False), (300., True)):
                with patch.dict(ev.PARTS, speed=lambda *_: [row(part='speed', condition='video', ms=ms)]):
                    code, text = quiet('--only', 'speed', '--out', folder)
                self.assertEqual((code, 'đo lại trước khi kết luận' in text), (0, warned))

    def test_real_video_part_measures_steadiness_and_light(self):
        def short(photo, folder):
            noisy, clean = make_sample(photo, folder)
            clip = probe(clean)
            path = folder/'short.mp4'
            with write_video(path, 192, 160, clip.fps, crf=10) as write:
                for frame in read_frames(clip, 0, 24/float(clip.fps)):
                    write(np.ascontiguousarray(frame[80:240, 120:312]))
            return noisy, path

        with tempfile.TemporaryDirectory() as folder, patch.object(ev, 'make_sample', short):
            code, _ = quiet('--only', 'video', '--out', folder)
            self.assertEqual(code, 0)
            report = json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
        rows = {(r['condition'], r['scale'], r['method']): r for r in report['rows']}
        self.assertEqual({k[:2] for k in rows}, {('phone', 2), ('phone', 4), ('lamp', 1)})
        self.assertLess(rows['phone', 2, 'vsr_fusion']['flicker'], rows['phone', 2, 'vsr_frame']['flicker'])
        self.assertGreater(rows['lamp', 1, 'deflicker']['psnr'], rows['lamp', 1, 'original']['psnr']+3)

    def test_errors_keep_their_vietnamese_letters_in_a_pipe(self):
        plain = {k: v for k, v in os.environ.items() if k not in ('PYTHONIOENCODING', 'PYTHONUTF8')}
        done = ev.subprocess.run([ev.sys.executable, ev.__file__, '--only', 'khong-co'], capture_output=True, env=plain)
        self.assertEqual(done.returncode, 2)
        self.assertIn('chỉ nhận', done.stderr.decode('utf-8'))

    def test_unknown_part_is_refused(self):
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            ev.main(['--only', 'khong-co'])


if __name__ == '__main__':
    unittest.main()
