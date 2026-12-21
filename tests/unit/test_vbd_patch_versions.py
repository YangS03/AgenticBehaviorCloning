import ast
import sys
from pathlib import Path
import unittest

from ars.world.physics.core import pins
from ars.world.physics.backends.vbd.history_patch import dependency_versions_supported


class VbdDependencyVersions(unittest.TestCase):
    def test_allowlist_is_a_nonempty_tuple_of_strings(self):
        self.assertIsInstance(pins.ALLOWED_WARP, tuple)
        self.assertTrue(pins.ALLOWED_WARP)
        self.assertTrue(all(isinstance(v, str) and v for v in pins.ALLOWED_WARP))

    def test_accepts_the_listed_cuda12_build(self):
        self.assertTrue(dependency_versions_supported('1.7.0', '1.18.0+cu12'))

    def test_rejects_unlisted_warp_builds(self):
        for warp in ('1.18.0', '1.18.0+cu13'):
            with self.subTest(warp=warp):
                self.assertFalse(dependency_versions_supported('1.7.0', warp))

    def test_newton_stays_an_exact_pin(self):
        self.assertFalse(dependency_versions_supported('1.6.0', '1.18.0+cu12'))

    def test_upstream_module_imports_nothing(self):
        tree = ast.parse(Path(pins.__file__).read_text(encoding='utf-8'))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or '.' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertFalse([name for name in names if name.split('.')[0] not in sys.stdlib_module_names])


if __name__ == '__main__':
    unittest.main()
