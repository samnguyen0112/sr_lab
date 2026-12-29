"""Use from a phone: requests that arrive through `tailscale serve`, and single photos saved as JPG."""
from io import BytesIO
import json
import re
import unittest

import numpy as np
from PIL import ExifTags, Image

from srlab.core.paths import WEB
from srlab.server.app import app, visible_change

PAGE = 'https://laptop.tail1234.ts.net'
TAKEN = '2026:12:20 18:30:05'


def picture(mode='RGB', alpha=128):
    image = Image.fromarray(np.random.default_rng(7).integers(0, 256, (40, 60, 3), np.uint8))
    if mode == 'RGBA':
        image.putalpha(alpha)
    exif = Image.Exif()
    exif[ExifTags.Base.DateTime] = TAKEN
    f = BytesIO()
    image.save(f, 'PNG', exif=exif)
    return f.getvalue()


class HomeScreenTests(unittest.TestCase):
    def get(self, path):
        with app.test_client().get(path, base_url=PAGE) as reply:
            self.assertEqual(reply.status_code, 200, path)
            return reply.data, reply.mimetype

    def test_icons_exist_in_the_sizes_the_manifest_promises(self):
        data, kind = self.get('/manifest.webmanifest')
        self.assertEqual(kind, 'application/manifest+json')
        manifest = json.loads(data)
        self.assertEqual((manifest['short_name'], manifest['display'], manifest['start_url']), ('SR Lab', 'standalone', '/'))
        self.assertEqual({i.get('purpose', 'any') for i in manifest['icons']}, {'any', 'maskable'})
        for icon in manifest['icons']+[{'src': '/apple-touch-icon.png', 'sizes': '180x180', 'type': 'image/png'}]:
            data, kind = self.get(icon['src'])
            with Image.open(BytesIO(data)) as image:
                self.assertEqual((f'{image.width}x{image.height}', kind), (icon['sizes'], icon['type']))
                if icon.get('purpose') == 'maskable' or 'apple' in icon['src']:
                    self.assertEqual(image.mode, 'RGB')  # phones cut the shape themselves; holes would turn black

    def test_page_names_them_and_the_helper_is_a_script_for_the_whole_site(self):
        page = self.get('/')[0].decode()
        for part in ('rel="manifest" href="/manifest.webmanifest"', 'rel="apple-touch-icon" href="/apple-touch-icon.png"',
                     'location.protocol==="https:")navigator.serviceWorker'):
            self.assertIn(part, page)
        self.assertEqual(self.get('/sw.js')[1], 'text/javascript')


class ShareTests(unittest.TestCase):
    def test_share_menu_sends_what_the_helper_expects(self):
        with app.test_client().get('/manifest.webmanifest', base_url=PAGE) as reply:
            target = json.loads(reply.data)['share_target']
        self.assertEqual((target['action'], target['method'], target['enctype']), ('/share', 'POST', 'multipart/form-data'))
        [files] = target['params']['files']
        self.assertEqual(files['accept'], ['image/*'])
        with app.test_client().get('/sw.js', base_url=PAGE) as reply:
            self.assertIn(f'getAll("{files["name"]}")', reply.data.decode())

    def test_without_the_helper_the_page_asks_to_share_again(self):
        # Android opens the page itself, so there may be no origin of ours to check.
        for origin in ('null', PAGE):
            reply = app.test_client().post('/share', base_url=PAGE, headers={'Origin': origin},
                                           data={'photos': (BytesIO(picture()), 'a.png')})
            self.assertEqual((reply.status_code, reply.headers['Location']), (303, '/?share'))
        self.assertEqual(app.test_client().post('/share', base_url=PAGE, headers={'Tailscale-Funnel-Request': '?1'}).status_code, 403)


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def cancel(self, page, origin, **headers):
        return self.client.post('/api/cancel', base_url=page, headers={'Origin': origin, **headers}).status_code

    def test_own_page_works_on_the_computer_and_through_tailscale(self):
        for page in ('http://127.0.0.1:7860', 'http://localhost:7860', PAGE, PAGE+':8443'):
            with self.subTest(page):
                with self.client.get('/', base_url=page) as reply:
                    self.assertEqual(reply.status_code, 200)
                self.assertEqual(self.cancel(page, page), 204)

    def test_other_pages_cannot_send_requests(self):
        for origin in ('https://evil.example', 'https://other.tail1234.ts.net', 'https://laptop.tail9.ts.net',
                       PAGE+':8443', PAGE.replace('https', 'http'), 'http://127.0.0.1:7860', 'null'):
            with self.subTest(origin):
                self.assertEqual(self.cancel(PAGE, origin), 403)
        self.assertEqual(self.cancel('http://127.0.0.1:7860', PAGE), 403)

    def test_other_addresses_are_refused(self):
        for host in ('evil.example', 'evilts.net', 'laptop.ts.net.evil.example', '192.168.1.20:7860'):
            with self.subTest(host):
                self.assertEqual(self.client.get('/', base_url='http://'+host).status_code, 400)

    def test_public_funnel_is_refused(self):
        funnel = {'Tailscale-Funnel-Request': '?1'}
        self.assertEqual(self.client.get('/', base_url=PAGE, headers=funnel).status_code, 403)
        self.assertEqual(self.cancel(PAGE, PAGE, **funnel), 403)

    def test_every_response_sets_no_referrer_including_errors(self):
        cases = (
            ('200 page', self.client.get('/', base_url=PAGE), 200),
            ('200 style', self.client.get('/style.css', base_url=PAGE), 200),
            ('204 cancel', self.client.post('/api/cancel', base_url=PAGE, headers={'Origin': PAGE}), 204),
            ('400 bad restore', self.client.post('/api/restore', base_url=PAGE, headers={'Origin': PAGE}), 400),
            ('400 untrusted host', self.client.get('/', base_url='http://evil.example'), 400),
            ('403 foreign origin', self.client.post('/api/cancel', base_url=PAGE, headers={'Origin': 'https://evil.example'}), 403),
            ('403 funnel', self.client.get('/', base_url=PAGE, headers={'Tailscale-Funnel-Request': '?1'}), 403),
            ('404 missing route', self.client.get('/no-such-page', base_url=PAGE), 404),
        )
        for label, reply, status in cases:
            with self.subTest(label), reply:
                self.assertEqual(reply.status_code, status)
                self.assertEqual(reply.headers.get('Referrer-Policy'), 'no-referrer')


class JpegTests(unittest.TestCase):
    def send(self, data, route='/api/restore', **fields):
        fields = {'method': 'detail', 'strength': '.5'} | fields
        return app.test_client().post(route, data={'image': (BytesIO(data), 'IMG_1.png'), **fields})

    def test_single_photo_as_jpg_keeps_size_and_date(self):
        for route, fields, size in (('/api/restore', {}, (60, 40)),
                                    ('/api/upscale', {'method': 'sr_bicubic', 'scale': '2'}, (120, 80))):
            with self.subTest(route):
                reply = self.send(picture(), route, format='jpg', **fields)
                self.assertEqual((reply.status_code, reply.mimetype), (200, 'image/jpeg'))
                self.assertIn('.jpg', reply.headers['Content-Disposition'])
                with Image.open(BytesIO(reply.data)) as image:
                    self.assertEqual((image.format, image.size), ('JPEG', size))
                    self.assertEqual(image.getexif()[ExifTags.Base.DateTime], TAKEN)

    def test_png_stays_the_default_and_the_choice_for_transparency(self):
        for data, fields in ((picture(), {}), (picture(), {'format': 'png'}), (picture('RGBA'), {'format': 'jpg'})):
            with self.subTest(fields):
                reply = self.send(data, **fields)
                self.assertEqual((reply.status_code, reply.mimetype), (200, 'image/png'))
                with Image.open(BytesIO(reply.data)) as image:
                    self.assertEqual(image.format, 'PNG')


class PageTests(unittest.TestCase):
    def test_phone_layout_is_served_and_loaded_before_the_scripts_that_use_it(self):
        client = app.test_client()
        with client.get('/phone.js') as reply:
            self.assertEqual((reply.status_code, reply.mimetype), (200, 'text/javascript'))
        with client.get('/') as reply:
            page = reply.get_data(as_text=True)
        self.assertLess(page.index('src="/phone.js"'), page.index('src="/video.js"'))

    def test_no_two_scripts_use_the_same_global_name(self):
        # The browser refuses the whole second file, and the page never finishes loading.
        seen = {}
        for path in sorted(WEB.glob('*.js')):
            if path.name == 'sw.js':  # runs on its own
                continue
            for name in re.findall(r'^(?:async )?(?:function\*?|const|let|var|class) +([\w$]+)', path.read_text(encoding='utf-8'), re.M):
                self.assertIsNone(seen.get(name), f'{name} is also in {path.name}')
                seen[name] = path.name
        self.assertGreater(len(seen), 100)

    def test_style_and_main_script_are_files_of_their_own(self):
        client = app.test_client()
        for path, kind in (('/style.css', 'text/css'), ('/main.js', 'text/javascript')):
            with client.get(path) as reply:
                self.assertEqual((reply.status_code, reply.mimetype), (200, kind))
                # A phone would go on using an old copy beside a new page otherwise.
                self.assertEqual(reply.headers['Cache-Control'], 'no-store')
                self.assertEqual(reply.headers['X-Content-Type-Options'], 'nosniff')
        page = client.get('/').get_data(as_text=True)
        self.assertNotIn('<style', page)
        self.assertLess(page.index('href="/style.css"'), page.index('</head>'))
        # The scripts share their names, so main.js, which the others build on, comes first.
        self.assertEqual(re.findall(r'<script src="/(\w+)\.js"></script>', page),
                         ['main', 'phone', 'video', 'batch', 'area', 'crop', 'map', 'resume'])


class ChangeTests(unittest.TestCase):
    """The page says so when a result can hardly be told from the photo."""
    def send(self, **fields):
        data = {'image': (BytesIO(picture()), 'a.png'), 'method': 'photo', **fields}
        reply = app.test_client().post('/api/restore', data=data)
        self.assertEqual(reply.status_code, 200)
        return reply

    def test_only_changes_large_enough_to_notice_count(self):
        before = np.full((40, 60, 3), 100, np.uint8)
        for step, share in ((0, 0), (5, 0), (6, 1), (-6, 1)):
            with self.subTest(step):
                after = before.copy()
                after[..., 1] = 100+step
                self.assertEqual(visible_change(before, after), share)
        half = before.copy()
        half[:, 30:] = 130
        self.assertAlmostEqual(visible_change(before, half), .5)

    def test_the_map_lights_up_from_the_same_level(self):
        with app.test_client().get('/map.js') as reply:
            level = int(re.search(r'MAP_FROM=(\d+)', reply.data.decode())[1])
        grey = np.full((8, 8, 3), 100, np.uint8)
        self.assertEqual((visible_change(grey, grey+level-1), visible_change(grey, grey+level)), (0, 1))
        with app.test_client().get('/') as reply:
            page = reply.data.decode()
        for part in ('id="mapOn"', 'id="mapCanvas"', 'id="mapNote"', 'src="/map.js"'):
            self.assertIn(part, page)

    def test_reply_measures_the_result_against_the_photo(self):
        self.assertEqual(float(self.send(strength='0').headers['X-Changed']), 0)
        reply = self.send(strength='1')
        with Image.open(BytesIO(picture())) as a, Image.open(BytesIO(reply.data)) as b:
            share = visible_change(np.array(a.convert('RGB')), np.array(b.convert('RGB')))
        self.assertAlmostEqual(float(reply.headers['X-Changed']), share, places=4)
        self.assertGreater(share, .1)

    def test_a_marked_area_is_not_judged(self):
        mask = BytesIO()
        Image.new('L', (60, 40), 255).save(mask, 'PNG')
        mask.seek(0)
        self.assertNotIn('X-Changed', self.send(area=(mask, 'area.png')).headers)


if __name__ == '__main__':
    unittest.main()
