"""Native body BVHs follow inertial-frame updates without changing physics state."""
import unittest
import warp as wp
from pathlib import Path

import mujoco
import newton
import numpy as np

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.assembly import make_solver


class MuJoCoBodyBvh(unittest.TestCase):
    def solver(self, mesh=False):
        ctx = RunContext.create(task_id='body-bvh', candidate_commit='0' * 40,
                                repository=Path(__file__).resolve().parents[2])
        asset = '<asset><mesh name="cube" vertex="-.02 -.03 -.04 -.02 -.03 .04 -.02 .03 -.04 -.02 .03 .04 .02 -.03 -.04 .02 -.03 .04 .02 .03 -.04 .02 .03 .04"/></asset>' if mesh else ''
        shape = 'type="mesh" mesh="cube"' if mesh else 'type="box" size=".02 .03 .04"'
        xml = ctx.temporary / 'neutral.xml'
        xml.write_text(f'''<mujoco model="neutral"><option gravity="0 0 0"/>{asset}<worldbody>
        <body name="a"><freejoint/><inertial pos="0 0 0" mass="1" quat=".70710678 0 0 .70710678" diaginertia=".03 .02 .01"/>
        <geom name="a1" {shape} pos=".1 0 0"/><geom name="a2" {shape} pos=".2 0 0"/></body>
        <body name="b" pos=".235 0 0"><freejoint/><inertial pos="0 0 0" mass="1" quat=".70710678 0 0 .70710678" diaginertia=".03 .02 .01"/>
        <geom name="b1" {shape}/><geom name="b2" {shape} pos=".1 0 0"/></body>
        </worldbody></mujoco>''')
        with wp.ScopedDevice('cpu'):
            builder = newton.ModelBuilder()
            builder.rigid_gap = 0
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(str(xml), collapse_fixed_joints=False)
            model = builder.finalize(device='cpu')
        config = SceneConfig.from_dict(dict(schema_version=1, bodies=[dict(name='a', position=[0,0,0], half_extents=[.02,.03,.04], density=1000, friction=.5)], solver='mujoco', contact_gap=0))
        return make_solver(model, config)

    def test_rotated_inertia_contact_and_notifications(self):
        for mesh in (False, True):
            with self.subTest(mesh=mesh):
                solver = self.solver(mesh)
                m, d = solver.mj_model, solver.mj_data
                mujoco.mj_forward(m, d)
                self.assertGreater(d.ncon, 0)
                self.assertTrue(all(set(c.geom) == {1, 2} and c.dist < 0 for c in d.contact[:d.ncon]))
                self.assertFalse(m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE))
                fields = ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'geom_contype', 'geom_conaffinity',
                          'exclude_signature', 'geom_pos', 'geom_quat', 'bvh_child', 'bvh_nodeid', 'bvh_aabb')
                before = {name: getattr(m, name).copy() for name in fields}
                state = {name: getattr(d, name).copy() for name in ('qpos', 'qvel', 'ctrl')}
                for _ in range(2):
                    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
                    for name, value in before.items():
                        np.testing.assert_array_equal(getattr(m, name), value, err_msg=name)
                    for name, value in state.items():
                        np.testing.assert_array_equal(getattr(d, name), value, err_msg=name)
                # Separation remains a genuine no-contact result with the refitted tree enabled.
                d.qpos[7] += 1
                mujoco.mj_forward(m, d)
                self.assertEqual(d.ncon, 0)


if __name__ == '__main__':
    unittest.main()
