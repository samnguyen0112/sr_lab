"""Photo list: results saved to a folder, one request per photo."""
from io import BytesIO
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from srlab.server import app as server
from srlab.server.app import app
from srlab.server import batch


def picture(w=60, h=40, mode='RGB', fmt='PNG', alpha=128):
    pixels = np.random.default_rng(w*h).integers(0, 256, (h, w, 3), np.uint8)
    image = Image.fromarray(pixels)
    if mode == 'RGBA':
        image.putalpha(alpha)
    f = BytesIO()
    image.save(f, fmt)
    return f.getvalue()


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/'SR Lab'
        for name, value in (('_root', self.root), ('_batches', batch.OrderedDict())):
            patcher = patch.object(batch, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = app.test_client()

    def send(self, name='IMG_1.jpg', data=None, route='/api/restore', **fields):
        fields = {'method': 'detail', 'batch': 'run-1', 'item': '1', 'strength': '.5'} | fields
        return self.client.post(route, data={'image': (BytesIO(data or picture()), name), **fields})

    def saved(self):
        return sorted(p.relative_to(self.root).name for p in self.root.rglob('*') if p.is_file())

    def test_saved_file_equals_the_single_photo_result(self):
        reply = self.send()
        self.assertEqual(reply.status_code, 200, reply.data)
        info = reply.get_json()
        self.assertEqual((info['name'], info['width'], info['height'], info['shrunk']),
                         ('IMG_1-detail-1x.png', 60, 40, False))
        self.assertEqual(reply.headers['X-Applied-Method'], 'detail')
        data = (Path(info['folder'])/info['name']).read_bytes()
        self.assertEqual(info['bytes'], len(data))
        self.assertEqual(data, self.send(batch='').data)
        got = self.client.get('/api/batch/run-1/'+info['name'])
        self.assertEqual((got.data, got.mimetype), (data, 'image/png'))
        got.close()

    def test_one_folder_per_run_and_no_overwriting(self):
        first = self.send('a.jpg', item='1').get_json()
        same_stem = self.send('A.heic', item='2').get_json()
        again = self.send('a.jpg', item='1').get_json()
        other = self.send('a.jpg', item='1', batch='run-2').get_json()
        self.assertEqual(first['name'], 'a-detail-1x.png')
        self.assertEqual(same_stem['name'], 'A (2)-detail-1x.png')
        self.assertEqual(again, first)
        self.assertEqual(first['folder'], same_stem['folder'])
        self.assertNotEqual(first['folder'], other['folder'])
        self.assertEqual(len(self.saved()), 3)

    def test_upscale_and_jpeg(self):
        info = self.send(route='/api/upscale', method='sr_bicubic', scale='2', format='jpg').get_json()
        self.assertEqual((info['name'], info['width'], info['height']), ('IMG_1-sr_bicubic-2x.jpg', 120, 80))
        with Image.open(Path(info['folder'])/info['name']) as im:
            self.assertEqual((im.format, im.size), ('JPEG', (120, 80)))

    def test_saved_jpeg_keeps_the_capture_date_without_location(self):
        exif = Image.Exif()
        exif[0x8769] = {0x9003: '2019:05:04 08:07:06'}
        exif[0x8825] = {1: 'N', 2: (10., 46., 0.)}
        f = BytesIO()
        Image.new('RGB', (60, 40)).save(f, 'JPEG', exif=exif)
        info = self.send(data=f.getvalue(), format='jpg').get_json()
        with Image.open(Path(info['folder'])/info['name']) as im:
            self.assertEqual(im.getexif().get_ifd(0x8769), {0x9003: '2019:05:04 08:07:06'})
            self.assertEqual(im.getexif().get_ifd(0x8825), {})

    def test_transparent_photo_stays_png(self):
        for alpha, ending in ((128, 'png'), (255, 'jpg')):
            info = self.send('logo.png', picture(mode='RGBA', alpha=alpha), item=str(alpha), format='jpg').get_json()
            self.assertTrue(info['name'].endswith(ending), info)

    def test_large_photo_is_shrunk_instead_of_refused(self):
        with patch.object(server, 'MAX_PIXELS', 600):
            info = self.send().get_json()
            self.assertEqual((info['width'], info['height'], info['shrunk']), (30, 20, True))
            self.assertEqual(self.send(batch='').status_code, 400)

    def test_names_cannot_leave_the_folder(self):
        for item, name in enumerate(('../../evil.png', r'..\..\evil.png', 'a:b*c?.png', '...', 'Ảnh Tết.jpg', 'x'*300+'.png')):
            info = self.send(name, item=str(item)).get_json()
            path = Path(info['folder'])/info['name']
            self.assertTrue(path.is_file())
            self.assertEqual(path.resolve().parent.parent, self.root.resolve())
        self.assertIn('Ảnh Tết-detail-1x.png', self.saved())
        for name in ('..%2F..%2Fsecret', 'khac.png'):
            self.assertEqual(self.client.get('/api/batch/run-1/'+name).status_code, 404)
        self.assertEqual(self.client.get('/api/batch/unknown/IMG_1-detail-1x.png').status_code, 404)

    def test_unreadable_photo_saves_nothing(self):
        self.assertEqual(self.send(data=b'not a photo').status_code, 400)
        self.assertEqual(self.send(method='nope').status_code, 400)
        self.assertFalse(self.root.exists())

    def test_full_disk_reports_the_folder_and_leaves_no_partial_file(self):
        with patch.object(batch.os, 'replace', side_effect=OSError(28, 'No space left')), self.assertLogs(app.logger):
            reply = self.send()
        self.assertEqual(reply.status_code, 507)
        self.assertIn(str(self.root), reply.get_json()['error'])
        self.assertEqual(self.saved(), [])

    def test_stop_saves_nothing(self):
        server.cancel('job-1')
        self.assertEqual(self.send(job='job-1').status_code, 409)
        self.assertFalse(self.root.exists())

    def test_show_opens_only_known_folders(self):
        opener = (batch.os, 'startfile') if sys.platform == 'win32' else (batch.subprocess, 'Popen')
        with patch.object(*opener) as opened:
            self.assertEqual(self.client.post('/api/batch/run-1/show').status_code, 404)
            opened.assert_not_called()
            self.send()
            self.assertEqual(self.client.post('/api/batch/run-1/show').status_code, 204)
            opened.assert_called_once()
            self.assertEqual(self.client.post('/api/batch/run-1/show', headers={'Origin': 'http://evil.test'}).status_code, 403)
            opened.assert_called_once()

    def test_folder_is_announced_and_defaults_to_downloads(self):
        self.assertEqual(self.client.get('/api/batch').get_json()['folder'], str(self.root))
        with patch.object(batch, '_root', None):
            self.assertEqual(batch.output_root().name, 'SR Lab')
            self.assertTrue(batch.output_root().is_absolute())

    def test_page_script_matches_the_markup(self):
        reply = self.client.get('/batch.js')
        self.assertEqual((reply.status_code, reply.mimetype), (200, 'text/javascript'))
        script = reply.get_data(as_text=True)
        reply.close()
        page = self.client.get('/').get_data(as_text=True)
        self.assertIn('src="/batch.js"', page)
        with self.client.get('/main.js') as reply:
            script += reply.get_data(as_text=True)
        ids = set(re.findall(r'\bid="(\w+)"', page))
        self.assertLessEqual(set(re.findall(r'\$\("(\w+)"\)', script)), ids)


if __name__ == '__main__':
    unittest.main()
