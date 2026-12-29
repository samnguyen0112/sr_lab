"""Colours, text sizes, icons and the logo of the page."""
import re
import unittest

from PIL import Image

from srlab.core.paths import WEB

STYLE = (WEB/'style.css').read_text(encoding='utf-8')
PAGE = (WEB/'index.html').read_text(encoding='utf-8')
SCRIPTS = {p.name: p.read_text(encoding='utf-8') for p in sorted(WEB.glob('*.js'))}
ROOT = re.search(r':root\{(.*?)\}', STYLE, re.S)[1]
COLOURS = dict(re.findall(r'--([\w-]+):\s*(#[0-9a-f]{3,6})\b', ROOT))
LOGO = {'ground': (18, 61, 51), 'coarse': (143, 214, 189), 'smooth': (255, 255, 255)}


def light(colour):
    digits = colour.lstrip('#')
    digits = digits if len(digits) == 6 else ''.join(2*c for c in digits)
    parts = [int(digits[n:n+2], 16)/255 for n in (0, 2, 4)]
    r, g, b = (v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in parts)
    return .2126*r+.7152*g+.0722*b


def contrast(one, other):
    a, b = sorted((light(one), light(other)), reverse=True)
    return (a+.05)/(b+.05)


class ColourTests(unittest.TestCase):
    def test_every_text_is_readable_on_its_ground(self):
        pairs = [('ink', 'white'), ('ink', 'paper'), ('ink', 'soft'), ('ink', 'info'),
                 ('muted', 'white'), ('muted', 'paper'), ('muted', 'soft'),
                 ('green', 'white'), ('green', 'paper'), ('green', 'soft'),
                 ('white', 'green'), ('white', 'deep'), ('white', 'stage'), ('accent', 'stage'),
                 ('pick', 'wash'), ('warnink', 'warn'), ('badink', 'bad'), ('badink', 'white')]
        for text, ground in pairs:
            with self.subTest(text=text, ground=ground):
                self.assertGreaterEqual(contrast(COLOURS[text], COLOURS[ground]), 4.5)
        self.assertGreaterEqual(contrast(COLOURS['edge'], COLOURS['white']), 3)  # outline of an empty tick box

    def test_colours_come_from_the_list_at_the_top(self):
        # White, the chequered ground of transparent photos, and black behind a video need no name.
        plain = {'#fff', '#ddd', '#f8f8f8', '#111'}
        rest = STYLE.replace(ROOT, '')
        found = set(re.findall(r'#(?:[0-9a-f]{6}|[0-9a-f]{3})(?![\w-])', rest))
        self.assertEqual(found-plain, set())

    def test_no_text_is_smaller_than_12_px(self):
        sizes = [float(s) for s in re.findall(r'font(?:-size)?:[^;}]*?(\d+(?:\.\d+)?)px', STYLE)]
        self.assertGreater(len(sizes), 50)
        self.assertEqual([s for s in sizes if 0 < s < 12], [])


class IconTests(unittest.TestCase):
    symbols = re.findall(r'<symbol id="([\w-]+)"', PAGE)

    def test_every_icon_that_is_used_exists(self):
        used = set(re.findall(r'href="#([\w-]+)"', PAGE))
        self.assertGreater(len(used), 15)
        for text in SCRIPTS.values():
            used |= set(re.findall(r'#(i-[\w-]+)', text)) | {'i-'+n for n in re.findall(r'\bicon\("([\w-]+)"', text)}
        self.assertEqual(used-set(self.symbols), set())
        self.assertEqual(len(self.symbols), len(set(self.symbols)))

    def test_every_method_has_one(self):
        for file, methods, icons in (('main.js', 'methods', 'methodIcons'), ('video.js', 'vMethods', 'vIcons')):
            names = re.findall(r'^ (\w+):\[', re.search(rf'^const {methods}=\{{\r?\n(.*?)^\}};', SCRIPTS[file], re.S | re.M)[1], re.M)
            chosen = dict(re.findall(r'(\w+):"([\w-]+)"', re.search(rf'^const {icons}=\{{(.*?)\}};', SCRIPTS[file], re.S | re.M)[1]))
            self.assertGreater(len(names), 2)
            self.assertEqual(set(chosen), set(names))
            self.assertEqual({'i-'+n for n in chosen.values()}-set(self.symbols), set())

    def test_so_does_every_part_of_the_settings_on_a_phone(self):
        rows = re.findall(r'^  panels:(\[\[.*?\]\]),', SCRIPTS['phone.js'], re.M)
        self.assertEqual(len(rows), 2)
        for row in rows:
            icons = re.findall(r'\["\w+","([\w-]+)","[^"]+"\]', row)
            self.assertEqual(len(icons), 5)
            self.assertEqual({'i-'+n for n in icons}-set(self.symbols), set())

    def test_they_are_drawn_in_one_place(self):
        body = PAGE[PAGE.index('</symbol>\n</svg>'.replace('\n', '\r\n' if '\r\n' in PAGE else '\n')):]
        drawn = [s for s in re.findall(r'<svg.*?</svg>', body, re.S) if '<use ' not in s]
        self.assertEqual(len(drawn), 1, drawn)  # the logo
        for name, text in SCRIPTS.items():
            self.assertNotIn('<path', text, name)


class LogoTests(unittest.TestCase):
    def colour(self, image, x, y):
        w, h = image.size
        return image.convert('RGBA').getpixel((round(x*(w-1)), round(y*(h-1))))[:3]

    def test_icon_files_show_the_divider_between_a_coarse_and_a_smooth_half(self):
        for name in ('icon-192.png', 'icon-512.png', 'icon-maskable.png', 'apple-touch-icon.png'):
            with self.subTest(name), Image.open(WEB/name) as image:
                self.assertEqual(self.colour(image, .5, .5), LOGO['ground'])
                self.assertEqual(self.colour(image, .39, .5), LOGO['coarse'])
                self.assertEqual(self.colour(image, .62, .5), LOGO['smooth'])
                self.assertEqual(self.colour(image, .5, .04), LOGO['ground'])

    def test_a_phone_that_cuts_a_circle_cuts_nothing_off(self):
        with Image.open(WEB/'icon-maskable.png') as image:
            size, ground = image.width, image.convert('RGB')
            for y in range(0, size, 4):
                for x in range(0, size, 4):
                    if (x-size/2)**2+(y-size/2)**2 > (.4*size)**2:
                        self.assertEqual(ground.getpixel((x, y)), LOGO['ground'], (x, y))


if __name__ == '__main__':
    unittest.main()
