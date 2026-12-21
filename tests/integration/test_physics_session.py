"""Built sessions declare PhysicsCaps once and expose checkpoints only through the public port."""
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.physics.seam import CheckpointPort, PhysicsCaps
from ars.base.project.loading import load_project

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


class PhysicsSessionCapsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get('ARS_TEST_TMP')
        cls.tmp = tempfile.TemporaryDirectory(dir=root) if root else tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)

    def build(self, name, **options):
        from ars.world.scene.compiler import compile_scene
        config = load_project(FIXTURES / f'{name}.json')[0]
        execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=Path(self.tmp.name) / 'cache', **options)
        self.addCleanup(execution.close)
        return execution

    def test_rigid_scene_caps(self):
        e = self.build('drop')
        self.assertIsInstance(e.caps, PhysicsCaps)
        self.assertEqual((e.caps.backend, e.caps.solver, e.caps.device), ('newton', e.config.solver, 'cpu'))
        self.assertEqual((e.caps.multi_world, e.caps.world_count, e.caps.particles, e.caps.rods), (False, 1, False, False))
        self.assertEqual((e.caps.cuda_graph, e.caps.checkpoints, e.caps.stages), (False, False, frozenset()))
        self.assertIsNone(e.checkpoints)
        e.step(2)
        self.assertIs(e.caps, e.caps)

    def test_particle_and_rod_caps_match_the_model(self):
        cloth = self.build('cloth')
        self.assertTrue(cloth.caps.particles)
        self.assertEqual(cloth.caps.particles, bool(cloth.model.particle_count))
        rope = self.build('rope')
        self.assertEqual(rope.caps.rods, bool(rope.rod_spans))

    def test_checkpoint_port_when_enabled(self):
        e = self.build('drop', checkpoints=True)
        self.assertTrue(e.caps.checkpoints)
        port = e.checkpoints
        self.assertIsInstance(port, CheckpointPort)
        port.validate(e.capture_checkpoint())
        with self.assertRaisesRegex(ValueError, 'checkpoint ready barrier required'):
            e.release_rigid()
        self.assertEqual(e.release_rigid(internal=True), e.rigid_drag_state())


if __name__ == '__main__':
    unittest.main()
