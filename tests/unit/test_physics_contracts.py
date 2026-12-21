"""base.contracts.physics.seam stays engine-free and core.Execution structurally provides PhysicsSession/CheckpointPort."""
import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest

from ars.base.contracts.physics.seam import CheckpointPort, PhysicsCaps, PhysicsSession, StateView

SRC = Path(__file__).resolve().parents[2] / 'src/ars'


def protocol_members(protocol):
    names = {n for n in vars(protocol) if not n.startswith('_')}
    return names | set(protocol.__annotations__)


def class_surface(path, name):
    """(methods and properties, `self.<x> =` assignments) of class `name` in `path`, without importing it."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    members = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    targets = [t for n in ast.walk(cls) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
               for t in (n.targets if isinstance(n, ast.Assign) else [n.target])]
    targets += [e for t in targets if isinstance(t, ast.Tuple) for e in t.elts]
    assigned = {t.attr for t in targets
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}
    return members, assigned


class PhysicsContractTest(unittest.TestCase):
    def test_contract_module_imports_only_the_standard_library(self):
        tree = ast.parse((SRC / 'base/contracts/physics/seam.py').read_text(encoding='utf-8'))
        top = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split('.')[0]
               for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in (n.names if isinstance(n, ast.Import) else [n])}
        self.assertEqual(top, {'__future__', 'contextvars', 'dataclasses', 'typing'})

    def test_caps_are_frozen_values(self):
        caps = PhysicsCaps(backend='newton', solver='mujoco', device='cpu', devices=frozenset({'cpu', 'cuda'}),
                           stages=frozenset(), multi_world=False, world_count=1, particles=False, rods=False,
                           cuda_graph=False, checkpoints=False)
        with self.assertRaises(FrozenInstanceError):
            caps.particles = True
        self.assertFalse(caps.batched_observation or caps.per_world_faults)
        self.assertEqual(caps, PhysicsCaps(**{f: getattr(caps, f) for f in caps.__dataclass_fields__}))

    def test_execution_provides_the_session_surface(self):
        members, assigned = class_surface(SRC / 'world/physics/core/execution/execution.py', 'Execution')
        missing = sorted(n for n in protocol_members(PhysicsSession) if n not in members | assigned)
        self.assertEqual(missing, [])

    def test_checkpoint_port_is_complete(self):
        members, _ = class_surface(SRC / 'world/physics/core/execution/execution.py', '_CheckpointPort')
        self.assertEqual(sorted(protocol_members(CheckpointPort) - members), [])

    def test_state_view_is_step_labelled(self):
        self.assertTrue({'generation', 'step'} <= set(StateView.__annotations__))


if __name__ == '__main__':
    unittest.main()
