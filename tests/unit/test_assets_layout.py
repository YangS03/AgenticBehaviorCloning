"""Assets layout ratchet (plan: assets layout, 12-19; tools/dev/assets_layout_rewrite.py moved the files).

1. The top of src/ars/world/assets holds only sources.py, limits.py, the package docs and the subpackages in RANK.
2. Static import edges inside world/assets (lazy imports included) follow RANK: a subpackage imports the root and
   lower-ranked subpackages only (shapes and mjcf share a rank and do not import each other). library imports only the
   root, and nothing outside library imports it.
3. Every package initialiser in world/assets is import-free (dev.LIGHT_READ_EDGES reads mjcf.surface through
   world/assets/__init__.py and mjcf/__init__.py).
4. An effect-owned generator (world/physics/effects/<engine>/*_mesh.py) imports only ars.base and ars.world.assets.
"""
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'src/ars/world/assets'
TOP = {'__init__.py', 'sources.py', 'limits.py', 'README.md', 'INTERFACES.md', '__pycache__'}
RANK = {'': 0, 'geometry': 1, 'shapes': 2, 'mjcf': 2, 'collision': 3, 'build': 4}
LIBRARY = 'library'


def imports(path, package):
    """Every module name a file imports (absolute, lazy ones included)."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name('.' * node.level + (node.module or ''), package) if node.level else node.module
            names += [base] + [f'{base}.{a.name}' for a in node.names]
    return names


def subpackage(module):
    """The assets subpackage ('' for the root) of a module name below ars.world.assets, else None."""
    if module != 'ars.world.assets' and not module.startswith('ars.world.assets.'):
        return None
    parts = module.split('.')[3:]
    return parts[0] if parts and (ASSETS / parts[0]).is_dir() else ''


class AssetsLayout(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(sorted({p.name for p in ASSETS.iterdir()} - TOP - set(RANK) - {LIBRARY}), [],
                         'no new top-level module in world/assets: put it in the subpackage of its responsibility')

    def test_import_order(self):
        bad = []
        for path in sorted(ASSETS.rglob('*.py')):
            rel = path.relative_to(ASSETS)
            source = rel.parts[0] if len(rel.parts) > 1 else ''
            package = '.'.join(['ars', 'world', 'assets', *rel.parts[:-1]])
            for name in imports(path, package):
                if name.startswith(('ars.world.robots', 'ars.world.physics', 'ars.world.render')):
                    bad.append(f'{rel}: {name}')
                target = subpackage(name)
                if target is None or target == source:
                    continue
                if target == LIBRARY or source == LIBRARY:
                    ok = target == ''
                else:
                    ok = RANK[target] < RANK[source]
                if not ok:
                    bad.append(f'{rel}: {name}')
        self.assertEqual(bad, [], 'assets import order: root < geometry < shapes, mjcf < collision < build; '
                                  'library imports only the root and only library imports it')

    def test_light_initialisers(self):
        heavy = []
        for path in sorted(ASSETS.rglob('__init__.py')):
            body = ast.parse(path.read_text(encoding='utf-8')).body
            if not all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) for n in body):
                heavy.append(str(path.relative_to(ASSETS)))
        self.assertEqual(heavy, [], 'world/assets package initialisers hold a docstring only')

    def test_effect_generators(self):
        bad = []
        for path in sorted((ROOT / 'src/ars/world/physics/effects').glob('*/*_mesh.py')):
            rel = path.relative_to(ROOT / 'src/ars/world/physics')
            package = '.'.join(['ars', 'world', 'physics', *rel.parts[:-1]])
            for name in imports(path, package):
                if name.startswith('ars') and not name.startswith(('ars.base', 'ars.world.assets')):
                    bad.append(f'{rel}: {name}')
        self.assertTrue(list((ROOT / 'src/ars/world/physics/effects').glob('*/*_mesh.py')))
        self.assertEqual(bad, [], 'an effect-owned mesh generator imports only ars.base and ars.world.assets')


if __name__ == '__main__':
    unittest.main()
