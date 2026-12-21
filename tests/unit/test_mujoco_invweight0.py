"""MuJoCo-Warp body_invweight0 matches MuJoCo C mj_setConst (ARS SolverMuJoCo override)."""
import copy
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

# A gear hinged through its own COM (MuJoCo C translational invweight0 = 0), a lever hinged off its COM and a free box.
MJCF = """<mujoco>
  <worldbody>
    <body name="gear" pos="0 0 0.1">
      <joint name="gear_hinge" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.05 0.01" mass="0.05"/>
    </body>
    <body name="lever" pos="0.3 0 0.1">
      <joint name="lever_hinge" type="hinge" axis="0 0 1"/>
      <geom type="box" pos="0.05 0 0" size="0.05 0.01 0.01" mass="0.02"/>
    </body>
    <body name="box" pos="0 0.3 0.1">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>"""


def native(solver):
    """MuJoCo C mj_setConst on a copy of the solver's MjModel with the device model's world-0 inertia."""
    model = copy.copy(solver.mj_model)
    for name in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
        getattr(model, name)[...] = getattr(solver.mjw_model, name).numpy().reshape(-1, *getattr(model, name).shape)[0]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return np.array(model.body_invweight0)


class BodyInvweight0(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp
        if not wp.is_cuda_available():
            raise unittest.SkipTest('MuJoCo-Warp body_invweight0 needs CUDA')
        import newton
        from ars.world.physics.backends.mujoco.bvh import SolverMuJoCo
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gear.xml'
            path.write_text(MJCF)
            scene = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(scene)
            scene.add_mjcf(str(path))
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            builder.replicate(scene, 2)
            cls.model = builder.finalize(device='cuda:0')
        cls.solver = SolverMuJoCo(cls.model, use_mujoco_cpu=False, use_mujoco_contacts=True)
        names = [cls.solver.mj_model.body(i).name for i in range(cls.solver.mj_model.nbody)]
        cls.gear, cls.lever, cls.box = (next(i for i, n in enumerate(names) if n.endswith(k)) for k in ('gear', 'lever', 'box'))

    def device(self):
        return self.solver.mjw_model.body_invweight0.numpy().reshape(-1, self.solver.mj_model.nbody, 2).astype(np.float64)

    def assert_native(self, device, reference):
        for world in range(device.shape[0]):
            np.testing.assert_allclose(device[world], reference, rtol=1e-4, atol=1e-6, err_msg=f'world {world}')
        self.assertEqual(reference[self.gear, 0], 0.0)
        self.assertGreater(reference[self.gear, 1], 0.0)
        self.assertGreater(reference[self.lever, 0], 0.0)

    def test_matches_mujoco_c_after_init(self):
        self.assertEqual(self.device().shape[0], 2)
        self.assert_native(self.device(), native(self.solver))

    def test_matches_mujoco_c_after_model_change(self):
        import newton
        self.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        self.assert_native(self.device(), native(self.solver))
        self.solver.notify_model_changed(newton.ModelFlags.ALL)
        self.assert_native(self.device(), native(self.solver))

    def test_per_world_inertia_change_keeps_zero_translation(self):
        import newton
        inertia = self.model.body_inertia.numpy()
        before = self.device()
        gear = int(self.solver.mjc_body_to_newton.numpy()[1, self.gear])
        inertia[gear] *= 2.0
        self.model.body_inertia.assign(inertia)
        try:
            self.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
            after = self.device()
            np.testing.assert_allclose(after[1, self.gear, 1], before[1, self.gear, 1] / 2.0, rtol=1e-4)
            np.testing.assert_allclose(after[0, self.gear], before[0, self.gear], rtol=1e-6)
            self.assertEqual(after[:, self.gear, 0].tolist(), [0.0, 0.0])
        finally:
            inertia[gear] /= 2.0
            self.model.body_inertia.assign(inertia)
            self.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

    def test_host_model_untouched(self):
        from ars.world.physics.backends.mujoco.bvh import native_body_invweight0
        host = np.array(self.solver.mj_model.body_invweight0)
        native_body_invweight0(self.solver.mj_model, self.solver.mjw_model)
        np.testing.assert_array_equal(np.array(self.solver.mj_model.body_invweight0), host)


class NoDofs(unittest.TestCase):
    def test_fixed_body_scene_initialises(self):  # MuJoCo nv = 0, so the dof/qpos fields are empty
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest('MuJoCo-Warp body_invweight0 needs CUDA')
        import newton
        from ars.world.physics.backends.mujoco.bvh import SolverMuJoCo
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        body = builder.add_link()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([builder.add_joint_fixed(-1, body)])
        solver = SolverMuJoCo(builder.finalize(device='cuda:0'), use_mujoco_cpu=False, use_mujoco_contacts=True)
        self.assertEqual(solver.mj_model.nv, 0)


if __name__ == '__main__':
    unittest.main()
