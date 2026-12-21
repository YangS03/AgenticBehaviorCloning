"""MuJoCo execution buffers fit exports without limiting independent Newton collision queries."""
import os
from pathlib import Path
import unittest

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.probes.inspection import penetration_pipeline
from ars.world.scene.compiler import compile_scene


class NewtonContactCapacity(unittest.TestCase):
    def test_mujoco_buffer_and_contact_readers(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        ctx = RunContext.create(task_id='newton-contact-capacity', candidate_commit='0' * 40,
                                repository=Path(__file__).resolve().parents[2])
        config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', mujoco_nconmax=16,
            bodies=[dict(name='box', position=[0, 0, .049], half_extents=[.05, .05, .05])],
            statics=[dict(name=f'static-{i}', kind='box', position=[i + 1, 0, .05], half_extents=[.05, .05, .05])
                     for i in range(32)]))
        for worlds in ((None,) if device == 'cpu' else (None, 3)):
            with self.subTest(worlds=worlds):
                e = compile_scene(config, device=device, use_cuda_graph=device != 'cpu', cache=ctx.cache,
                                  num_worlds=worlds)
                self.addCleanup(e.close)
                capacity = 0 if device == 'cpu' else e.solver.mjw_data.naconmax
                self.assertEqual(e.contacts.rigid_contact_max, capacity)
                self.assertIsNone(e.model.rigid_contact_max)
                e.step(2)
                if device != 'cpu':
                    e.solver.update_contacts(e.contacts)
                    self.assertEqual(int(e.contacts.rigid_contact_count.numpy()[0]),
                                     int(e.solver.mjw_data.nacon.numpy()[0]))
                    self.assertGreater(int(e.contacts.rigid_contact_count.numpy()[0]), 0)
                if worlds is None:
                    collision = penetration_pipeline(e)
                    contacts = collision.contacts()
                    self.assertGreater(contacts.rigid_contact_max, capacity)
                    collision.collide(e.state_0, contacts)
                    self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
                else:
                    health = e.health_signals()
                    self.assertTrue((health['contact_count'] > 0).all())
                self.assertIsNone(e.fault)


if __name__ == '__main__':
    unittest.main()
