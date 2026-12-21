"""Checkpoint admission pins the upstream solver and the audited ARS adhesion adapter (Newton 1.9:
world.physics.backends.mujoco.bvh re-exports the upstream SolverMuJoCo, so it is no separate owner)."""
import hashlib
from inspect import getfile
from pathlib import Path
import unittest
from unittest.mock import patch

from newton.solvers import SolverMuJoCo
from ars.world.physics.effects.mujoco.adhesion import SolverMuJoCo as AdhesionSolverMuJoCo
from ars.world.physics.effects.mujoco.plasticity import SolverMuJoCo as PlasticSolverMuJoCo
from ars.world.physics.effects.mujoco.cables import cables
from ars.world.physics.effects.mujoco.cut_meshes import cutting_solver
from ars.world.physics.effects.mujoco.pins import PINS
from ars.world.physics.backends.mujoco.checkpoint import SOURCE_PINS, _mujoco_sources

PINNED = {'newton': SOURCE_PINS['newton'], **{name: pin.sha256 for name, pin in PINS.items()}}


def adapter(cls=SolverMuJoCo, cpu=True):
    solver = object.__new__(cls)
    solver.use_mujoco_cpu = cpu
    return solver


class MuJoCoCheckpointSources(unittest.TestCase):
    def test_pins_match_the_checked_out_sources(self):
        for name, owner in (('newton', SolverMuJoCo), ('adhesion', AdhesionSolverMuJoCo),
                            ('plasticity', PlasticSolverMuJoCo), ('cables', cables(SolverMuJoCo)),
                            ('cut_meshes', cutting_solver(SolverMuJoCo))):
            path = Path(getfile(owner))
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.subTest(source=name):
                self.assertEqual(actual, PINNED[name],
                                 f'{path} changed (sha256 {actual}, pinned {PINNED[name]}): audit it for new '
                                 'solver state, then update its pin (effects/mujoco/pins.py, or SOURCE_PINS)')

    def test_exact_owners_record_separate_pinned_sources(self):
        upstream = _mujoco_sources(object.__new__(SolverMuJoCo))
        self.assertEqual(set(upstream), {'newton'})
        adhesion = _mujoco_sources(adapter(AdhesionSolverMuJoCo))
        self.assertEqual(set(adhesion), {'newton', 'adhesion'})
        self.assertEqual(adhesion['newton'], upstream['newton'])

    def test_owner_order_matches_the_solver_sources(self):
        plastic = _mujoco_sources(adapter(PlasticSolverMuJoCo))
        self.assertEqual(list(plastic), ['newton', 'adhesion', 'plasticity'])
        cut = _mujoco_sources(adapter(cutting_solver(PlasticSolverMuJoCo)))
        self.assertEqual(list(cut), ['newton', 'cut_meshes', 'adhesion', 'plasticity'])
        cabled = _mujoco_sources(adapter(cables(PlasticSolverMuJoCo)))
        self.assertEqual(list(cabled), ['newton', 'cables', 'adhesion', 'plasticity'])

    def test_cut_meshes_over_cables_is_refused_like_cables_over_cut(self):
        for kind in (cutting_solver(cables(SolverMuJoCo)), cables(cutting_solver(SolverMuJoCo))):
            with self.subTest(kind=kind.__qualname__), self.assertRaisesRegex(RuntimeError, 'unadapted'):
                _mujoco_sources(object.__new__(kind))

    def test_unknown_subclasses_are_rejected(self):
        for parent in (SolverMuJoCo, AdhesionSolverMuJoCo):
            unknown = type('UnknownSolver', (parent,), {})
            with self.subTest(parent=parent.__module__), self.assertRaisesRegex(RuntimeError, 'unadapted.*UnknownSolver'):
                _mujoco_sources(object.__new__(unknown))

    def test_source_mismatch_names_file_and_both_hashes(self):
        original = Path.read_bytes
        for filename, label in (('solver_mujoco.py', 'newton'), ('adhesion.py', 'adhesion')):
            def changed(path):
                data = original(path)
                return data + b'\n# changed source\n' if path.name == filename else data
            with self.subTest(source=label), patch.object(Path, 'read_bytes', changed):
                with self.assertRaises(RuntimeError) as caught:
                    _mujoco_sources(adapter(AdhesionSolverMuJoCo))
                message = str(caught.exception)
                self.assertIn('source mismatch: ' + label, message)
                self.assertIn(filename, message)
                self.assertIn('pinned ' + PINNED[label], message)
                self.assertIn('newton ', message)


if __name__ == '__main__':
    unittest.main()
