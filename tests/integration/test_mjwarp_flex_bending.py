"""MuJoCo-Warp 2D flex bending in float32: the ARS relative-coordinate kernel conserves momentum and matches MuJoCo C.

The upstream kernel multiplies absolute positions by the bending stencil; away from the world origin its float32
rounding is a net force on the flex (world.physics.backends.mujoco.mjwarp_flex_bending). Fixture: a 1.1 mm nylon strap with a
tapered tip, 0.4 m from the origin, as in examples/playground/cable-tie.
"""
import os
import unittest

import numpy as np

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
CUDA_LANE = DEVICE != 'cpu'
NX, SPACING, ROWS, THICK, TAPER, TIP = 25, 0.0025, 0.0014, 0.0011, 0.012, 0.0004


def strap_xml(gravity, pinned, taper=True):
    """A strap along +x. With taper its last 12 mm narrow to a 0.4 mm tip: thin triangles, bending coefficients near 1e7 N/m."""
    pts, tri = [], []
    for k in range(NX):
        u = max(0.0, 1 - (NX - 1 - k) * SPACING / TAPER) if taper else 0.0
        h = (ROWS + u * (TIP - ROWS)) / 2
        pts += [k * SPACING, -h, 0, k * SPACING, h, 0]
        if k:
            a = 2 * (k - 1)
            tri += [a, a + 2, a + 3, a, a + 3, a + 1]
    pin = '<pin id="0 1 2 3"/>' if pinned else ''
    return f"""<mujoco><option timestep="0.0005" gravity="0 0 {gravity}" integrator="discrete"><flag contact="disable"/></option>
<worldbody><flexcomp name="strap" type="direct" dim="2" point="{' '.join(f'{v:.6g}' for v in pts)}"
 element="{' '.join(map(str, tri))}" pos="0.4 0.1 0.3" radius="0.0005" mass="0.0005" rgba=".9 .9 .9 1">{pin}
 <edge equality="false"/><elasticity young="2.3e9" poisson="0.4" thickness="{THICK}" damping="2e-3" elastic2d="both"/>
</flexcomp></worldbody></mujoco>"""


def cuda_available():
    import warp as wp
    wp.init()
    return wp.get_cuda_device_count() > 0


def rest_qpos(m):
    return np.zeros(m.nq)


def momentum_after(m, qpos, steps):
    """|net momentum| of the free, flat, force-free strap after `steps` MuJoCo-Warp steps from rest, kg m/s."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    with wp.ScopedDevice(DEVICE):
        mw = mjw.put_model(m)
        dw = mjw.put_data(m, d, nconmax=8, njmax=8)
        for _ in range(steps):
            mjw.step(mw, dw)
        v = dw.qvel.numpy()[0].reshape(-1, 3)
    return float(np.linalg.norm((m.body_mass[m.flex_vertbodyid][:, None] * v).sum(0)))


class FlexBendingFloat32(unittest.TestCase):
    upstream_momentum = None

    @classmethod
    def setUpClass(cls):
        import mujoco
        from ars.world.physics.backends.mujoco import mjwarp_flex_bending as patch
        if CUDA_LANE and cuda_available() and not patch.installed():     # the upstream kernel, before any test patches it
            m = mujoco.MjModel.from_xml_string(strap_xml(0, pinned=False))
            cls.upstream_momentum = momentum_after(m, rest_qpos(m), 200)

    def test_fingerprint_and_idempotent_install(self):
        from ars.world.physics.backends.mujoco import mjwarp_flex_bending as patch
        patch.install()
        patch.install()
        self.assertTrue(patch.installed())

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_free_strap_keeps_zero_momentum(self):
        import mujoco
        from ars.world.physics.backends.mujoco import mjwarp_flex_bending as patch
        m = mujoco.MjModel.from_xml_string(strap_xml(0, pinned=False))
        q = rest_qpos(m)
        weight = 0.0005 * 9.81
        before = self.upstream_momentum
        patch.install()
        after = momentum_after(m, q, 200)
        # 200 steps = 0.1 s: a momentum p means a mean net force p / 0.1 s. Allowed: 0.2 % of the strap's weight.
        self.assertLess(after / 0.1, 0.002 * weight, (before, after))
        if before is not None:                       # only when this process had not patched before the tests
            self.assertGreater(before, 20 * after, (before, after))

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_bent_strap_forces_match_mujoco_c(self):
        """Rolled without stretch into a 50 mm arc: the elastic forces equal MuJoCo C's (float64) and sum to zero."""
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        from ars.world.physics.backends.mujoco import mjwarp_flex_bending as patch
        patch.install()
        m = mujoco.MjModel.from_xml_string(strap_xml(0, pinned=False))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        s, radius = d.flexvert_xpos[:, 0] - d.flexvert_xpos[:, 0].min(), 0.05
        q = np.zeros((len(s), 3))
        q[:, 0], q[:, 2] = radius * np.sin(s / radius) - s, radius * (1 - np.cos(s / radius))
        d.qpos[:] = q.ravel()
        mujoco.mj_forward(m, d)
        with wp.ScopedDevice(DEVICE):
            mw = mjw.put_model(m)
            dw = mjw.put_data(m, d, nconmax=8, njmax=8)
            mjw.forward(mw, dw)
            gpu = dw.qfrc_spring.numpy()[0].reshape(-1, 3)
        cpu = d.qfrc_spring.reshape(-1, 3)
        scale = np.abs(cpu).max()
        self.assertGreater(scale, 1.0, 'the load case must bend the strap')
        # Per vertex, float32 positions (30 nm steps at 0.4 m) times 1e7 N/m leave about 1 % of the peak force.
        self.assertLess(np.abs(gpu - cpu).max(), 0.03 * scale, scale)
        self.assertLess(np.abs(gpu.sum(0)).max(), 1e-4 * scale, scale)        # upstream: 1.3e-3 of the peak, a net 4.6 mN


if __name__ == '__main__':
    unittest.main()
