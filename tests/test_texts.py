"""The words of the page and of the server: one name per thing, short and true."""
import ast
from html import unescape
import re
import unittest

from srlab.core.paths import ROOT, WEB
from srlab.image.recommendations import LABELS
from srlab.image.restore import MAX_PIXELS
from srlab.image.superres import MAX_OUTPUT_PIXELS
from srlab.server.app import MAX_OPEN_PIXELS, MAX_UPLOAD
from srlab.server.video_api import MAX_SECONDS, MAX_UPLOAD as MAX_VIDEO

read = lambda path: path.read_text(encoding='utf-8').replace('\r', '')
PAGE = read(WEB/'index.html')
SCRIPTS = {path.name: read(path) for path in sorted(WEB.glob('*.js'))}
GUIDES = {name: re.search(rf'<dialog id="{name}">(.*?)</dialog>', PAGE, re.S)[1] for name in ('guide', 'vGuide')}
# Names that were replaced; some of them stood next to each other for the same thing.
OLD = ('Vùng chọn', 'vùng chọn', 'Cắt vùng', 'Áp dụng cho', 'Tăng chi tiết 1×', 'Công cụ nâng cao', 'Chỉnh tiếp từ ảnh này',
       'Kích thước ảnh ra')
ALGORITHMS = ('Real-ESRGAN', 'FFDNet', 'DnCNN', 'CodeFormer', 'YuNet', 'Non-local', 'Super Resolution', 'optical flow')


def methods(file, table):
    body = re.search(rf'^const {table}=\{{\n(.*?)^\}};', SCRIPTS[file], re.S | re.M)[1]
    return {key: texts for key, *texts in re.findall(r'^ (\w+):\["(.*?)","(.*?)","(.*?)"\],?$', body, re.M)}


def messages(path):
    """Strings of a Python file without its docstrings."""
    tree = ast.parse(read(path))
    docs = {id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body and isinstance(node.body[0], ast.Expr)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs]


class NameTests(unittest.TestCase):
    def test_old_names_are_gone(self):
        texts = {'index.html': PAGE, **SCRIPTS, **{str(p.relative_to(ROOT)): '\n'.join(messages(p)) for p in (ROOT/'srlab').rglob('*.py')},
                 'README.md': read(ROOT/'README.md'), 'KIEM-THU.md': read(ROOT/'docs'/'KIEM-THU.md')}
        for file, text in texts.items():
            for name in OLD:
                with self.subTest(file=file, name=name):
                    self.assertNotIn(name, text)

    def test_the_page_and_the_server_use_the_same_name_for_a_method(self):
        names = {key: texts[0] for key, texts in methods('main.js', 'methods').items()}
        self.assertGreater(len(names), 20)
        self.assertEqual(names['detail'], 'Làm nét cạnh')
        for key, label in LABELS.items():
            with self.subTest(key):
                self.assertEqual(names[key], label)

    def test_enlarging_and_looking_closer_are_two_words(self):
        for file, text in {'index.html': PAGE, **SCRIPTS, 'README.md': read(ROOT/'README.md')}.items():
            for line in text.split('\n'):
                if re.search(r'[Cc]hụm|chạm hai lần', line):
                    with self.subTest(file=file, line=line[:80]):
                        self.assertNotRegex(line, r'([Cc]hụm|chạm hai lần)[^.|]{0,30}phóng')


class DescriptionTests(unittest.TestCase):
    tables = {**methods('main.js', 'methods'), **methods('video.js', 'vMethods')}

    def test_each_method_is_told_in_at_most_two_sentences(self):
        for key, (name, short, long) in self.tables.items():
            if key == 'face':  # its warning is longer on purpose
                continue
            with self.subTest(key):
                self.assertLessEqual(len(re.findall(r'[.!?](?=\s|$)', long)), 2, long)
                self.assertLessEqual(len(long), 190, long)
                self.assertTrue(long.endswith('.'))

    def test_algorithms_are_named_only_at_the_end_of_the_guide(self):
        for key, texts in self.tables.items():
            for name in ALGORITHMS:
                with self.subTest(key=key, name=name):
                    self.assertNotIn(name, ' '.join(texts))
        for guide, text in GUIDES.items():
            start = text.index('<summary>Mô hình đang dùng</summary>')
            self.assertEqual(text.count('<summary>', start), 1, guide)  # the last part
            self.assertIn('Real-ESRGAN', text[start:])
            for name in ALGORITHMS:
                with self.subTest(guide=guide, name=name):
                    self.assertNotIn(name, text[:start])

    def test_the_warning_about_ai_faces_is_untouched(self):
        self.assertEqual(self.tables['face'][2], 'Làm rõ khuôn mặt nhỏ hoặc mờ. Chi tiết do AI đoán; màu mắt, tàn nhang, nốt ruồi có thể sai. '
                                                 'Không dùng để nhận mặt.')
        self.assertRegex(GUIDES['guide'], r'Khuôn mặt AI</b>[^<]*AI đoán[^<]*không dùng để nhận mặt')

    def test_face_strength_note_matches_default(self):
        from srlab.image import face
        note = re.search(r'<p id="strengthNote"[^>]*>(.*?)</p>', PAGE, re.S)
        self.assertIsNotNone(note)
        self.assertEqual([int(n) for n in re.findall(r'\d+', note[1])], [round(face.DEFAULT_STRENGTH*100)])


class GuideTests(unittest.TestCase):
    def test_the_guide_goes_by_what_one_wants_to_do(self):
        parts = {name: re.findall(r'<summary>(.*?)</summary>', text) for name, text in GUIDES.items()}
        self.assertEqual(parts['guide'], ['Bắt đầu', 'Trên điện thoại', 'Chọn cách xử lý', 'Phóng to ảnh', 'Chỉnh một phần ảnh', 'Nhiều ảnh cùng lúc',
                                          'So sánh và lưu', 'Video', 'Đo chất lượng', 'Giới hạn cần biết', 'Mô hình đang dùng'])
        self.assertEqual(parts['vGuide'], ['Bắt đầu', 'Chọn cách phóng', 'Khử nhấp nháy ánh sáng', 'So sánh và lưu', 'Khi chạy đoạn dài',
                                           'Đo chất lượng', 'Giới hạn cần biết', 'Mô hình đang dùng'])

    def test_every_control_it_names_is_on_the_page(self):
        # A bold name that is on no button, label or method sends the reader looking for something that is not there.
        outside = unescape(re.sub(r'<dialog.*?</dialog>', '', PAGE, flags=re.S))+'\n'.join(SCRIPTS.values())
        for guide, text in GUIDES.items():
            for name in re.findall(r'<b>(.*?)</b>', text):
                name = re.sub(r'\s*…\s*ảnh$', '', unescape(name))
                if name in ('Thêm vào MH chính', 'Thêm vào màn hình chính', 'Chia sẻ', '1:30'):  # of the phone, or an example
                    continue
                with self.subTest(guide=guide, name=name):
                    self.assertIn(name, outside)

    def test_its_limits_are_the_ones_in_the_code(self):
        limits = GUIDES['guide'][GUIDES['guide'].index('Giới hạn cần biết'):]
        for part in (f'{MAX_UPLOAD >> 20} MiB', f'{MAX_PIXELS//10**6} MP', f'{MAX_OPEN_PIXELS//10**6} MP', f'{MAX_OUTPUT_PIXELS//10**6} MP'):
            self.assertIn(part, limits)
        for k in (2, 3, 4):
            self.assertIn(f'{int(MAX_OUTPUT_PIXELS/k**2/1e5)/10:g} MP với ×{k}'.replace('.', ','), limits)
        self.assertIn(f'{MAX_SECONDS//60} phút', GUIDES['vGuide'])
        self.assertIn(f'{MAX_VIDEO >> 20} MiB', GUIDES['vGuide'])


if __name__ == '__main__':
    unittest.main()
