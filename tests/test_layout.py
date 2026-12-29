"""Commands work from any folder, the folders in paths.py exist, and the code groups stay in order."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('core', 'image', 'video', 'bench', 'server')


class LayoutTests(unittest.TestCase):
    def test_commands_start_from_another_folder(self):
        with TemporaryDirectory() as elsewhere:
            for command in ('app.py', 'scripts/evaluate_all.py', 'scripts/evaluate_v4.py'):
                with self.subTest(command=command):
                    run = subprocess.run([sys.executable, str(ROOT/command), '--help'], cwd=elsewhere, capture_output=True, timeout=60)
                    self.assertEqual(run.returncode, 0, run.stderr[-600:])
                    self.assertIn(b'usage: '+Path(command).name.encode(), run.stdout)

    def test_paths_point_at_the_project(self):
        from srlab.core import paths
        self.assertEqual(paths.ROOT, ROOT)
        for file in (paths.WEB/'index.html', paths.MODELS/'README.md', paths.SAMPLE):
            self.assertTrue(file.is_file(), file)
        self.assertEqual(paths.LOCAL_MODELS, ROOT/'models_local')

    def test_a_group_imports_only_from_those_before_it(self):
        for place, group in enumerate(GROUPS):
            files = list((ROOT/'srlab'/group).glob('*.py'))
            self.assertTrue(files, group)
            for file in files:
                used = re.findall(r'^\s*from srlab\.(\w+)', file.read_text(encoding='utf-8'), re.M)
                self.assertLessEqual(set(used), set(GROUPS[:place+1]), file.name)


if __name__ == '__main__':
    unittest.main()
