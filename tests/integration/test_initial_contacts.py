"""Initial diagnostics use solver filtering without hiding same-articulation contacts."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import newton
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.probes.inspection import read_penetration
from ars.world.physics.core.assembly import make_solver
from ars.agent_workflows_verified.checks.ars import _contacts_text


class InitialContacts(unittest.TestCase):
    def test_filtered_parent_and_unfiltered_pair(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        ctx = RunContext.create(task_id='initial-contacts', candidate_commit='0' * 40,
                                repository=Path(__file__).resolve().parents[2])
        with wp.ScopedDevice(device):
            wp.config.kernel_cache_dir = str(ctx.cache)
            builder = newton.ModelBuilder()
            builder.rigid_gap = 0
            builder.add_mjcf('''<mujoco><worldbody>
              <body name="parent"><freejoint/><geom type="sphere" size=".1"/>
                <body name="child" pos=".05 0 0"><joint type="hinge"/><geom type="sphere" size=".1"/>
                  <body name="mount" pos="0 .05 0"><geom type="sphere" size=".1"/></body>
                  <body name="tip" pos=".05 0 0"><joint type="hinge"/><geom type="sphere" size=".1"/></body>
                </body>
              </body>
            </worldbody></mujoco>''', collapse_fixed_joints=False)
            model = builder.finalize(device=device)
            config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', contact_gap=0,
                bodies=[dict(name='placeholder', position=[0, 0, 0], half_extents=[.1, .1, .1], density=1000, friction=.5)]))
            solver = make_solver(model, config)
            state = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            result = read_penetration(SimpleNamespace(model=model, solver=solver), state)
        rows = {tuple(sorted(name.rsplit('/', 1)[-1] for name in row['between'])): row for row in result['rows']}
        # Newton 1.9 filters weld groups at build time as MuJoCo does: mount is welded to child, so the model itself
        # filters (mount, parent) and the probe never sees it.
        self.assertNotIn(('mount', 'parent'), rows)
        self.assertTrue(rows[('parent', 'tip')]['collision_enabled'])
        reference = mujoco.MjData(solver.mj_model)
        mujoco.mj_forward(solver.mj_model, reference)
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        enabled = {tuple(sorted(map(int, mapping[c.geom]))) for c in reference.contact[:reference.ncon]}
        self.assertEqual({tuple(sorted(row['shape_indices'])) for row in rows.values() if row['collision_enabled']}, enabled)
        reason = _contacts_text(result['rows'])
        self.assertNotIn('worldbody/parent / worldbody/parent/child:', reason)
        self.assertNotIn('mount:', reason)
        self.assertIn('worldbody/parent / worldbody/parent/child/tip:', reason)


if __name__ == '__main__':
    unittest.main()
