"""Batch pipeline seams that codemods moved under it: the qualification stub's render inputs and the drop-check import."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

LIB = Path(__file__).resolve().parents[2] / 'tools/asset_library'


class AssetLibraryRegressionTests(unittest.TestCase):
    def test_qualification_stub_carries_render_materials(self):
        sys.path.insert(0, str(LIB))
        try:
            import render_check
        finally:
            sys.path.pop(0)
        import ars.world.physics.core.builders.rigid, ars.world.robots.adapters.newton, ars.world.scene.engine  # noqa: F401
        with patch.dict(sys.modules, newton=MagicMock(), warp=MagicMock()), \
                patch('ars.world.scene.engine.warp_initialized'), \
                patch('ars.world.physics.core.builders.rigid.build_ground'), \
                patch('ars.world.robots.adapters.newton.add_instances'):
            execution = render_check.qualification_model(SimpleNamespace(gravity=-9.81, objects=[], solver='mujoco'), 'cpu', None)
        self.assertEqual((execution.render_materials, execution.render_srgb), ({}, ()))  # read by world.physics.core.render_export
        self.assertEqual(execution.model_bindings, ())

    def test_batch_imports_drop_check_from_its_module(self):
        tree = ast.parse((LIB / 'batch.py').read_text(encoding='utf-8'))
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and n.module.endswith('drop_check')}
        self.assertEqual(modules, {'ars.app.evaluation.assets.drop_check'})
        self.assertIsNotNone(importlib.util.find_spec('ars.app.evaluation.assets.drop_check'))


if __name__ == '__main__':
    unittest.main()
