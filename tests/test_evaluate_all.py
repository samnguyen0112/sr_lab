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

from scripts import evaluate_all as ev
from srlab.bench.benchmark import _scores
from srlab.bench.video_bench import make_sample
from srlab.image.superres import interpolate
from srlab.video.video_io import probe, read_frames, write_video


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
        self.assertEqual({r['scale'] for r in rows if not r['note']}, {2})
        notes = [r for r in rows if r['note']]
        self.assertEqual([r['scale'] for r in notes], [4])
        self.assertIn('×4', notes[0]['note'])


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
    def save(self, folder, name, parts, made='2026-01-01T00:00:00', moc=None, rows=()):
        report = {'parts': parts, 'made': made, 'rows': list(rows)}
        if moc is not None:
            report['moc'] = moc
        (Path(folder)/f'{name}.json').write_text(json.dumps(report), encoding='utf-8')

    def test_previous_run_must_cover_the_same_parts(self):
        # Replaced old "latest run" lookup with fixed per-part baseline ("moc") sorted by "made".
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(ev.baseline(root, 'repair'))
            self.save(folder, 'truoc', ['repair', 'speed'], made='2026-01-01T00:00:00', moc=['repair', 'speed'])
            self.save(folder, '20260102-000000', ['speed'], made='2026-01-02T00:00:00', moc=['speed'])
            self.save(folder, '20260103-000000', ['repair'], made='2026-01-03T00:00:00', moc=None)  # no moc: ignored
            (root/'20260104-000000.json').write_text('{broken', encoding='utf-8')
            (root/'20260105-000000.json').write_text('[]', encoding='utf-8')
            (root/'20260106-000000.json').write_text(json.dumps({'parts': None, 'rows': [], 'moc': ['repair']}), encoding='utf-8')
            (root/'20260107-000000.json').write_text(json.dumps({'parts': ['repair'], 'rows': ['not-a-dict'], 'moc': ['repair']}), encoding='utf-8')
            self.assertEqual(ev.baseline(root, 'repair')[0].stem, 'truoc')
            self.assertEqual(ev.baseline(root, 'speed')[0].stem, '20260102-000000')
            # Newer "made" beats alphabetically larger filename ("truoc").
            self.save(folder, '20260108-000000', ['repair'], made='2026-01-08T00:00:00', moc=['repair'])
            self.assertEqual(ev.baseline(root, 'repair')[0].stem, '20260108-000000')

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


class FixedBaselineAndSafetyTests(unittest.TestCase):
    """Coverage for A (fixed baseline), B (no false OK), C (speed), D (metrics) and M2–M9."""

    def test_fixed_baseline_catches_gradual_drift_and_updates_only_with_moc_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            # First run becomes baseline ("moc": ["enlarge"]).
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                          row(sample='night', method='sr_ai', psnr=30.)]):
                code, _ = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 0)
            first = json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
            self.assertEqual(first['moc'], ['enlarge'])

            # Gradual drift (-0.08 dB each run): run 2 (-0.08) still OK, run 3 (-0.16 total) MUST fail with code 1.
            codes = []
            for psnr in (29.92, 29.84, 29.84):
                with patch.dict(ev.PARTS, enlarge=lambda *_, p=psnr: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                                      row(sample='night', method='sr_ai', psnr=p)]):
                    code, _ = quiet('--only', 'enlarge', '--out', folder)
                codes.append(code)
            self.assertEqual(codes, [0, 1, 1])

            # Non-moc runs never become a new baseline even when better.
            before = set(Path(folder).glob('*.json'))
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                          row(sample='night', method='sr_ai', psnr=32.)]):
                code, _ = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 0)
            newest = (set(Path(folder).glob('*.json')) - before).pop()
            self.assertEqual(json.loads(newest.read_text(encoding='utf-8'))['moc'], [])

            # --moc sets a new baseline; a subsequent 30.0 run now drops below 32.0 -> exit 1.
            before = set(Path(folder).glob('*.json'))
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                          row(sample='night', method='sr_ai', psnr=32.)]):
                code, _ = quiet('--only', 'enlarge', '--moc', '--out', folder)
            self.assertEqual(code, 0)
            moc_file = (set(Path(folder).glob('*.json')) - before).pop()
            self.assertEqual(json.loads(moc_file.read_text(encoding='utf-8'))['moc'], ['enlarge'])
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                          row(sample='night', method='sr_ai', psnr=30.)]):
                code, _ = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 1)

            # Separate per-part baselines: running repair,enlarge sets repair as moc while comparing enlarge to its moc.
            before = set(Path(folder).glob('*.json'))
            with patch.dict(ev.PARTS,
                            repair=lambda *_: [row(part='repair', sample='portrait', scale=1, method='denoise', psnr=29.)],
                            enlarge=lambda *_: [row(sample='night', method='sr_bicubic', psnr=28.),
                                                row(sample='night', method='sr_ai', psnr=32.)]):
                code, _ = quiet('--only', 'repair,enlarge', '--out', folder)
            self.assertEqual(code, 0)
            newest = (set(Path(folder).glob('*.json')) - before).pop()
            self.assertEqual(json.loads(newest.read_text(encoding='utf-8'))['moc'], ['repair'])

    def test_failed_or_empty_part_never_becomes_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(ev.PARTS,
                            repair=lambda *_: (_ for _ in ()).throw(RuntimeError('boom')),
                            enlarge=lambda *_: [],
                            speed=lambda *_: [row(part='speed', condition='video', method='video', ms=None, note='Bỏ qua: RAM')]):
                with patch('sys.stderr', io.StringIO()):
                    code, _ = quiet('--only', 'repair,enlarge,speed', '--moc', '--out', folder)
            self.assertEqual(code, 2)
            saved = json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
            self.assertEqual(saved['moc'], [])
            self.assertIn('repair', saved['errors'])
            self.assertNotIn('speed', saved['errors'])

    def test_missing_measurements_and_blanked_metrics_are_reported_as_worse(self):
        old = [
            row(sample='night', method='sr_bicubic', psnr=28., ssim=.85),
            row(sample='night', method='sr_ai', psnr=30., ssim=.90),
            row(sample='night', method='sr_text', psnr=31., ssim=.92),
            row(sample='rieng.png', source='9999', method='sr_ai', psnr=29., ssim=.88),
        ]
        # sr_text disappears, sr_ai loses PSNR (None), custom rieng.png not passed this time.
        new = [
            row(sample='night', method='sr_bicubic', psnr=28., ssim=.85),
            row(sample='night', method='sr_ai', psnr=None, psnr_infinite=False, ssim=.90),
        ]
        got = ev.compare(old, new)
        self.assertTrue(got['quality_worse'])
        self.assertEqual(len(got['missing']), 2)
        self.assertEqual(len(got['skipped_custom']), 1)

        # Speed missing measurement is listed under missing but does NOT set quality_worse.
        sp_old = [row(part='speed', sample=None, source=None, condition='video', method='vsr_frame', ms=50., psnr=None, ssim=None)]
        sp_new = [row(part='speed', sample=None, source=None, condition='video', method='video', ms=None, psnr=None, ssim=None, note='Bỏ qua: RAM')]
        sp_got = ev.compare(sp_old, sp_new)
        self.assertFalse(sp_got['quality_worse'])
        self.assertEqual(len(sp_got['missing']), 1)

        # CLI prints MẤT SỐ ĐO and exits 1 when a built-in measurement disappears.
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in old[:3]]):
                self.assertEqual(quiet('--only', 'enlarge', '--out', folder)[0], 0)
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in new]):
                code, text = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 1)
            self.assertIn('MẤT SỐ ĐO', text)

        # Custom sample omitted on next run: info line only, NOT MẤT SỐ ĐO, exit code 0.
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in (old[0], old[1], old[3])]):
                self.assertEqual(quiet('--only', 'enlarge', '--out', folder)[0], 0)
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in (old[0], old[1])]):
                code, text = quiet('--only', 'enlarge', '--out', folder)
            self.assertEqual(code, 0)
            self.assertNotIn('MẤT SỐ ĐO', text)
            self.assertIn('rieng.png', text)

    def test_zero_matched_measurements_returns_code_2_and_never_claims_ok(self):
        with tempfile.TemporaryDirectory() as folder:
            ref_path = Path(folder)/'old_repair.json'
            ref_path.write_text(json.dumps({
                'parts': ['repair'], 'moc': ['repair'], 'made': '2026-01-01T00:00:00',
                'rows': [row(part='repair', sample='portrait', scale=1, method='denoise')],
            }), encoding='utf-8')
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(part='enlarge', sample='night', scale=2, method='sr_ai')]):
                code, text = quiet('--only', 'enlarge', '--compare', str(ref_path), '--out', folder)
            self.assertEqual(code, 2)
            self.assertNotIn('Không có số đo chất lượng nào kém đi', text)
            self.assertIn('--moc', text)

    def test_video_rows_only_swallows_input_errors_and_main_isolates_part_crash(self):
        from srlab.bench import video_bench as vb
        self.assertTrue(hasattr(vb, 'VideoInputError'))
        self.assertTrue(issubclass(vb.VideoInputError, ValueError))

        # Unexpected ValueError inside benchmark_video must NOT become a note.
        with patch.object(ev, 'benchmark_video', side_effect=ValueError('BUG: shape mismatch')):
            with self.assertRaises(ValueError):
                ev.video_rows()

        # In main(), crashing video still runs enlarge, saves JSON with errors['video'], and exits 2.
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(ev.PARTS,
                           video=lambda *_: (_ for _ in ()).throw(ValueError('BUG: shape mismatch')),
                           enlarge=lambda *_: [row(sample='night', method='sr_bicubic'), row(sample='night', method='sr_ai')]):
            with patch('sys.stderr', io.StringIO()):
                code, _ = quiet('--only', 'video,enlarge', '--out', folder)
            self.assertEqual(code, 2)
            saved = json.loads(next(Path(folder).glob('*.json')).read_text(encoding='utf-8'))
            self.assertIn('video', saved['errors'])
            self.assertEqual(saved['moc'], ['enlarge'])

        # Ctrl+C stops immediately.
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(ev.PARTS, repair=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt)):
            with self.assertRaises(KeyboardInterrupt):
                quiet('--only', 'repair,enlarge', '--out', folder)

    def test_speed_timeout_noisy_stdout_bad_json_ram_threshold_and_photo_speed(self):
        # C4: RAM threshold 1.35x (1.25x ignored, 1.40x reported).
        self.assertIsNone(ev._changed('ram_mb', 500., 625.))
        self.assertTrue(ev._changed('ram_mb', 500., 700.))

        # C1: timeout passed and TimeoutExpired recorded as error -> exit code 2.
        calls = []

        def fake_timeout(*args, **kwargs):
            calls.append(kwargs.get('timeout'))
            raise ev.subprocess.TimeoutExpired(args[0], kwargs.get('timeout', 600))

        with patch.object(ev, 'free_mb', return_value=1e6), patch.object(ev.subprocess, 'run', fake_timeout):
            rows = ev.speed_rows(jobs=(('repair', 64, 64),))
        self.assertEqual(calls, [600])
        self.assertIn('600', rows[0]['note'])
        with tempfile.TemporaryDirectory() as folder, patch.dict(ev.PARTS, speed=lambda *_: rows):
            code, _ = quiet('--only', 'speed', '--out', folder)
        self.assertEqual(code, 2)

        # C2: stray stdout lines around speed JSON must not break parsing; garbage stdout becomes error (exit 2).
        payload = ev._SPEED_TAG + json.dumps([row(part='speed', condition='repair', method='learned', ms=12.3)])
        noisy = ev.subprocess.CompletedProcess([], 0, f'OpenVINO info line\n{payload}\ntrailing text\n', '')
        with patch.object(ev, 'free_mb', return_value=1e6), patch.object(ev.subprocess, 'run', return_value=noisy):
            parsed = ev.speed_rows(jobs=(('repair', 64, 64),))
        self.assertEqual((len(parsed), parsed[0]['ms'], parsed[0]['note']), (1, 12.3, None))

        bad_json = ev.subprocess.CompletedProcess([], 0, 'not json at all\n', '')
        with patch.object(ev, 'free_mb', return_value=1e6), patch.object(ev.subprocess, 'run', return_value=bad_json):
            bad_rows = ev.speed_rows(jobs=(('repair', 64, 64),))
        self.assertTrue(bad_rows[0]['note'])
        with tempfile.TemporaryDirectory() as folder, patch.dict(ev.PARTS, speed=lambda *_: bad_rows):
            self.assertEqual(quiet('--only', 'speed', '--out', folder)[0], 2)

        # C3 + M5: measure_speed for repair & enlarge uses denoise_level outside timer and sets device.
        for job, want_method in (('repair', 'learned'), ('enlarge', 'sr_ai')):
            order = []
            real_dl = ev.denoise_level
            real_pc = ev.time.perf_counter

            def track_dl(*a, **k):
                order.append('denoise_level')
                return real_dl(*a, **k)

            def track_pc():
                order.append('timer')
                return real_pc()

            with patch.object(ev, 'denoise_level', track_dl), patch.object(ev.time, 'perf_counter', track_pc):
                sp = ev.measure_speed(job, 64, 64)
            self.assertEqual(len(sp), 1)
            self.assertEqual(sp[0]['method'], want_method)
            self.assertGreater(sp[0]['ms'], 0)
            self.assertIn(sp[0]['device'], ('GPU', 'CPU'))
            self.assertEqual(order[0], 'denoise_level')
            self.assertEqual(order.count('denoise_level'), 1)

    def test_video_measured_identical_and_mixed_frames_and_summary_display(self):
        from srlab.bench import video_bench as vb
        a = np.full((64, 64, 3), 100, np.uint8)
        b = np.full((64, 64, 3), 110, np.uint8)  # 10 grey levels off on BT.601 Y'
        # All identical -> psnr=None, psnr_infinite=True
        same = vb._measured('vsr_fusion', [a, a, a], [a, a, a])
        self.assertIsNone(same['psnr'])
        self.assertTrue(same['psnr_infinite'])
        # Mixed (1 identical, 2 off by 10 -> mean MSE = (0 + 100 + 100)/3 = 200/3)
        mixed = vb._measured('vsr_fusion', [a, a, a], [a, b, b])
        self.assertFalse(mixed['psnr_infinite'])
        self.assertAlmostEqual(mixed['psnr'], 10*math.log10(255**2/(200/3)), places=6)
        # No identical frames -> mean of per-frame PSNRs
        c = np.full((64, 64, 3), 120, np.uint8)
        diff = vb._measured('vsr_fusion', [a, a], [b, c])
        self.assertFalse(diff['psnr_infinite'])
        want_mean = (10*math.log10(255**2/100) + 10*math.log10(255**2/400)) / 2
        self.assertAlmostEqual(diff['psnr'], want_mean, places=6)

        # D2: worst_ssim_sample in JSON summary, header names PSNR, and ∞ printed when all identical.
        rows = [
            row(part='enlarge', condition='sr_clean', scale=2, sample='night', method='sr_bicubic', psnr=28., ssim=.80),
            row(part='enlarge', condition='sr_clean', scale=2, sample='photo', method='sr_bicubic', psnr=30., ssim=.90),
            row(part='enlarge', condition='sr_clean', scale=2, sample='night', method='sr_ai', psnr=29., ssim=.85),
            row(part='enlarge', condition='sr_clean', scale=2, sample='photo', method='sr_ai', psnr=33., ssim=.91),
            row(part='repair', condition='clean', scale=1, sample='a', method='input', psnr=None, psnr_infinite=True, ssim=1.),
        ]
        summary = ev.summarize(rows)
        ai = next(g for g in summary if g['method'] == 'sr_ai')
        self.assertEqual(ai['worst_sample'], 'night')
        self.assertEqual(ai['worst_ssim_sample'], 'photo')
        buf = io.StringIO()
        with redirect_stdout(buf):
            ev._print_quality(rows)
        printed = buf.getvalue()
        self.assertIn('mẫu tệ nhất (PSNR)', printed)
        self.assertIn('∞', printed)

    def test_16bit_gray_photo_read_matches_app_shared_helper(self):
        from PIL import Image
        from srlab.image import photo as photo_mod
        self.assertTrue(hasattr(photo_mod, 'from_16bit_gray'))
        arr = np.full((48, 48), 16384, dtype=np.uint16)  # 16384/257 ≈ 64
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'gray16.png'
            Image.fromarray(arr).save(p, 'PNG')
            rgb = ev._read(p)
        np.testing.assert_array_equal(rgb, 64)

    def test_mutations_m2_m3_m6_m7_m8_m9_are_caught(self):
        # M2: _repair actually restores noisy input (does not return input unchanged).
        rng = np.random.default_rng(7)
        clean = ev.night()[:64, :64]
        noisy = np.uint8(np.clip(clean.astype(np.int16) + rng.normal(0, 15, clean.shape), 0, 255))
        fixed = ev._repair(noisy, 'denoise', .55, {})
        self.assertFalse(np.array_equal(fixed, noisy))

        # M3: _enlarge runs real AI (differs from bicubic / strength 0).
        low = cv.resize(ev.night()[:128, :128], (64, 64), interpolation=cv.INTER_AREA)
        ai = ev._enlarge(low, 2, 'sr_ai', .55)
        bic = ev.upscale_rgb(low, 2, 'sr_bicubic')
        self.assertFalse(np.array_equal(ai, bic))

        # M6: _gpu_mb divides bytes by _MB (1 MiB).
        class FakeCore:
            def get_property(self, _dev, _prop):
                return {'a': 50 * ev._MB, 'b': 14 * ev._MB}
        with patch('srlab.core.engine.gpu_name', return_value='Test GPU'), patch('srlab.core.engine._core', return_value=FakeCore()):
            self.assertEqual(ev._gpu_mb(), 64.0)

        # M7: free_mb on Windows returns finite positive MB, not inf.
        if ev.sys.platform == 'win32':
            avail = ev.free_mb()
            self.assertTrue(math.isfinite(avail) and 0 < avail < 1e7)

        # M8: --compare compares against the specified file instead of the folder baseline.
        with tempfile.TemporaryDirectory() as folder:
            folder_p = Path(folder)
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', psnr=30.)]):
                self.assertEqual(quiet('--only', 'enlarge', '--out', folder)[0], 0)
            other = folder_p/'custom_ref.json'
            other.write_text(json.dumps({
                'parts': ['enlarge'], 'moc': ['enlarge'], 'made': '2025-01-01T00:00:00',
                'rows': [row(sample='night', psnr=35.)],
            }), encoding='utf-8')
            with patch.dict(ev.PARTS, enlarge=lambda *_: [row(sample='night', psnr=30.)]):
                code, text = quiet('--only', 'enlarge', '--compare', str(other), '--out', folder)
            self.assertEqual(code, 1)
            self.assertIn('35,00 → 30,00', text)

        # M9: --photo and --video are actually forwarded to PARTS.
        with tempfile.TemporaryDirectory() as folder:
            pic = Path(folder)/'mine.png'
            cv.imencode('.png', ev.night()[:64, :64, ::-1])[1].tofile(pic)
            vid = Path(folder)/'mine.mp4'
            vid.write_bytes(b'0')
            seen_photos, seen_videos = [], []
            with patch.dict(ev.PARTS,
                            enlarge=lambda photos, _: (seen_photos.extend(s.name for s in photos), [row(sample='mine.png')])[1],
                            video=lambda _, videos: (seen_videos.extend(p.name for p in videos), [row(part='video', sample='mine.mp4')])[1]):
                code, _ = quiet('--only', 'enlarge,video', '--photo', str(pic), '--video', str(vid), '--out', folder)
            self.assertEqual(code, 0)
            self.assertIn('mine.png', seen_photos)
            self.assertIn('mine.mp4', seen_videos)

    def test_new_measurements_not_in_baseline_print_info_without_changing_exit_code(self):
        base = [
            row(sample='night', method='sr_bicubic', psnr=28., ssim=.85),
            row(sample='night', method='sr_ai', psnr=30., ssim=.90),
        ]
        extra = [
            row(sample='moi.png', source='aaaa', method='sr_bicubic', psnr=27., ssim=.82),
            row(sample='moi.png', source='aaaa', method='sr_ai', psnr=29., ssim=.88),
        ]
        got = ev.compare(base, base + extra)
        self.assertEqual(got['matched'], 2)
        self.assertEqual(len(got['extra']), 2)
        self.assertFalse(got['quality_worse'])

        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in base]):
                self.assertEqual(quiet('--only', 'enlarge', '--out', folder)[0], 0)
            with patch.dict(ev.PARTS, enlarge=lambda *_: [dict(r) for r in base + extra]):
                code, text = quiet('--only', 'enlarge', '--out', folder)
        self.assertEqual(code, 0)
        self.assertNotIn('MẤT SỐ ĐO', text)
        self.assertIn('2', text)
        self.assertIn('moi.png', text)
        self.assertIn('chưa được so', text)

    def test_ram_skipped_speed_sizes_are_separate_from_missing_and_all_skipped_exits_0(self):
        sp_320_bic = row(part='speed', sample=None, source=None, condition='video', width=320, height=180,
                         method='vsr_bicubic', ms=1., psnr=None, ssim=None)
        sp_320_frm = row(part='speed', sample=None, source=None, condition='video', width=320, height=180,
                         method='vsr_frame', ms=70., psnr=None, ssim=None)
        sp_1080_bic = row(part='speed', sample=None, source=None, condition='video', width=1920, height=1080,
                          method='vsr_bicubic', ms=20., psnr=None, ssim=None)
        sp_1080_frm = row(part='speed', sample=None, source=None, condition='video', width=1920, height=1080,
                          method='vsr_frame', ms=2500., psnr=None, ssim=None)
        skip_1080 = row(part='speed', sample=None, source=None, condition='video', width=1920, height=1080,
                        method='video', ms=None, psnr=None, ssim=None,
                        note='Bỏ qua: cần khoảng 2882 MB RAM trống, đang có 1200 MB. Hãy đóng bớt ứng dụng.')
        skip_320 = row(part='speed', sample=None, source=None, condition='video', width=320, height=180,
                       method='video', ms=None, psnr=None, ssim=None,
                       note='Bỏ qua: cần khoảng 320 MB RAM trống, đang có 200 MB. Hãy đóng bớt ứng dụng.')

        # 1) Partial RAM skip: separate info line, NOT under MẤT SỐ ĐO, exit 0.
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(ev.PARTS, speed=lambda *_: [dict(r) for r in (sp_320_bic, sp_320_frm, sp_1080_bic, sp_1080_frm)]):
                self.assertEqual(quiet('--only', 'speed', '--out', folder)[0], 0)
            with patch.dict(ev.PARTS, speed=lambda *_: [dict(r) for r in (sp_320_bic, sp_320_frm, skip_1080)]):
                code, text = quiet('--only', 'speed', '--out', folder)
            self.assertEqual(code, 0)
            self.assertNotIn('MẤT SỐ ĐO', text)
            self.assertIn('1920×1080', text)
            self.assertIn('RAM', text)

            # 2) Method missing for another reason STILL appears under MẤT SỐ ĐO, while RAM skip stays separate.
            with patch.dict(ev.PARTS, speed=lambda *_: [dict(r) for r in (sp_320_bic, skip_1080)]):
                code, text = quiet('--only', 'speed', '--out', folder)
            self.assertEqual(code, 0)
            self.assertIn('MẤT SỐ ĐO: 1', text)
            self.assertIn('vsr_frame', text)
            missing_block = text.split('MẤT SỐ ĐO: 1', 1)[1].splitlines()[1]
            self.assertNotIn('1920×1080', missing_block)

            # 3) ALL sizes skipped for low RAM: explain why, do NOT suggest --moc, exit 0 (not 2).
            with patch.dict(ev.PARTS, speed=lambda *_: [dict(r) for r in (skip_320, skip_1080)]):
                code, text = quiet('--only', 'speed', '--out', folder)
            self.assertEqual(code, 0)
            self.assertNotIn('MẤT SỐ ĐO', text)
            self.assertNotIn('--moc', text)
            self.assertNotIn('Không có số đo chất lượng nào kém đi', text)
            self.assertIn('thiếu RAM', text)

    def test_module_docstring_mentions_fixed_baseline_not_previous_run(self):
        doc = (ev.__doc__ or '').lower()
        self.assertNotIn('previous run', doc)
        self.assertIn('baseline', doc)


if __name__ == '__main__':
    unittest.main()
