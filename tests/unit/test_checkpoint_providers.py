"""Checkpoint providers (format v3) read as source, without importing a backend: every provider declares the
protocol, and every backend module a provider file imports is pinned (its PINNED set names it, and the guard in its
identity() covers it: source fingerprints, versions or audited methods)."""
import ast
from pathlib import Path
import unittest

SRC = Path(__file__).resolve().parents[2] / 'src'
PROVIDERS = {  # file -> provider classes
    'ars/world/physics/core/execution/checkpoint.py': ('NativeCheckpoint', 'RuntimeCheckpoint'),
    'ars/world/physics/backends/mujoco/checkpoint.py': ('MuJoCoCheckpoint',),
    'ars/world/physics/backends/superdex/checkpoint.py': ('SuperDexCheckpoint',),
    'ars/world/physics/coupling/one_way/checkpoint.py': ('OneWayCheckpoint',),
    'ars/world/physics/backends/vbd/checkpoint.py': ('ParticleHistory', 'VBDRigidCheckpoint'),
    'ars/world/physics/backends/fba/checkpoint.py': ('FBAHistory',),
    'ars/world/physics/effects/common/particle_constraints/checkpoint.py': ('BoundaryCheckpoint',),
    'ars/world/physics/core/execution/worlds_checkpoint.py': ('WorldCheckpoint',),
    'ars/world/physics/control/checkpoint.py': ('ControlStackCheckpoint',),
    'ars/world/physics/effects/common/cutting/checkpoint.py': ('CuttingCheckpoint',),
    'ars/world/physics/effects/common/wiping/checkpoint.py': ('WipingCheckpoint',),
    'ars/app/evaluation/checkpoint.py': ('EvaluationCheckpoint',),
}
BACKENDS = ('newton', 'mujoco', 'mujoco_warp', 'mochi_physics', 'superdex_physics', 'ars.world.physics.')
# The Newton session itself (core/ before S6): the provider version covers what it reads there.
SESSION = ('ars.world.physics.core.execution.execution', 'ars.world.physics.core.execution.worlds', 'ars.world.physics.core.execution.health')
METHODS = {'identity', 'check_live', 'capture', 'validate', 'restore'}


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield package + '.' + node.module if node.level else node.module


class CheckpointProviders(unittest.TestCase):
    def test_pin_coverage(self):
        for file in PROVIDERS:
            if not file.startswith('ars/world/physics/'):
                continue
            tree = ast.parse((SRC / file).read_text(encoding='utf-8'))
            pinned = next((ast.literal_eval(n.value.args[0]) if n.value.args else () for n in tree.body
                           if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'PINNED' for t in n.targets)),
                          None)
            with self.subTest(file=file):
                self.assertIsNotNone(pinned, 'provider module without PINNED')
                module = file[:-3].replace('/', '.')
                package = module.rsplit('.', 1)[0]
                for name in _imports(tree, package):
                    if (not name.startswith(BACKENDS) or name.startswith(package + '.checkpoint') or name == module
                            or name in SESSION):
                        continue
                    if name.startswith(package + '.') and package.startswith('ars.world.physics.backends.fba'):
                        name = 'ars.world.physics.backends.fba'
                    covered = any(name == p or name.startswith(p + '.') or p.startswith(name + '.') for p in pinned)
                    self.assertTrue(covered, f'{file} imports {name}, which its PINNED does not name')

    def test_protocol_members(self):
        for file, classes in PROVIDERS.items():
            tree = ast.parse((SRC / file).read_text(encoding='utf-8'))
            found = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
            for name in classes:
                with self.subTest(provider=name):
                    cls = found[name]
                    assigned = {t.id for n in ast.walk(cls) for t in getattr(n, 'targets', ()) if isinstance(t, ast.Name)}
                    assigned |= {t.attr for n in ast.walk(cls) for t in getattr(n, 'targets', ()) if isinstance(t, ast.Attribute)}
                    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
                    bases = {getattr(b, 'id', None) for b in cls.bases}
                    self.assertTrue({'namespace', 'version'} <= assigned, name)
                    self.assertTrue('json_fields' in assigned or 'ArrayProvider' in bases, name)
                    self.assertTrue(METHODS <= methods or 'ArrayProvider' in bases and 'identity' in methods, name)

    def test_composer_imports_no_engine_module(self):
        tree = ast.parse((SRC / 'ars/base/sim/checkpoint/composer.py').read_text(encoding='utf-8'))
        imported = set(_imports(tree, 'ars.base.sim.checkpoint'))
        self.assertFalse({n for n in imported if n.startswith(('ars.world', 'ars.app', 'ars.core'))})


if __name__ == '__main__':
    unittest.main()
