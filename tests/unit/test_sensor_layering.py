"""Sensor plans and renderer implementations depend only towards the render contract."""
import ast
import importlib.util
from pathlib import Path
import unittest


class SensorLayeringTests(unittest.TestCase):
    def test_import_graph(self):
        root = Path(__file__).resolve().parents[2] / 'src'
        render = root / 'ars/world/render'
        backends = ('newton_warp', 'nyx', 'ovrtx')
        sensors = [render / 'capture.py']
        paths = sensors + [path for name in backends for path in (render / name).rglob('*.py')]
        self.assertTrue(all(path.is_file() for path in sensors))
        for path in paths:
            package = '.'.join(path.relative_to(root).parts[:-1])
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = '.' * node.level + (node.module or '')
                    module = importlib.util.resolve_name(module, package) if node.level else module
                    names = [module, *(module + '.' + alias.name for alias in node.names)]
                for name in names:
                    if path in sensors:
                        self.assertFalse(name.startswith(('ars.app.runtime.', 'ars.app.', 'ars.world.render.')) and
                                         not name.startswith('ars.world.render.contract'), (path, name))
                    else:
                        self.assertFalse(name.startswith('ars.world.render.capture'), (path, name))
