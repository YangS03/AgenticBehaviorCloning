"""MuJoCo-Warp box-box contacts: a face-parallel resting box pair keeps MuJoCo C's 4 contacts on CUDA.

MuJoCo-Warp collides box-box pairs on its convex path (native CCD + multiccd) unless NATIVECCD is disabled. On 3.15, for
the resting pair in tests/fixtures/mjwarp_boxbox_drop.xml and its near-copies that path returns 0 or 8 contacts instead
of 4. In the tabletop the stacked cube then free-falls a substep when it gets 0 and bounces. ARS disables NATIVECCD on
MuJoCo-Warp by default (world.physics.solvers.MJWARP_DEFAULT_DISABLE), so box-box uses MuJoCo's box-box collider as on MuJoCo C.
See docs/testing/physics-acceptance.md.
"""
import os
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests' / 'fixtures' / 'mjwarp_boxbox_drop.xml'
SPURIOUS = ROOT / 'tests' / 'fixtures' / 'mjwarp_boxbox_spurious.xml'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
CUDA_LANE = DEVICE != 'cpu'
WORLDS = 1024  # the fixture state plus near-copies: heights +-1 um, tilts +-1e-9 rad (fixed seed)


def cuda_available():
    import warp as wp
    wp.init()
    return wp.get_cuda_device_count() > 0


def states():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    q = np.tile(m.qpos0, (WORLDS, 1))
    rng = np.random.default_rng(0)
    for adr in m.jnt_qposadr:  # both free joints
        q[1:, adr + 2] += rng.uniform(-1e-6, 1e-6, WORLDS - 1)
        q[1:, adr + 4:adr + 6] += rng.uniform(-5e-10, 5e-10, (WORLDS - 1, 2))
        q[:, adr + 3:adr + 7] /= np.linalg.norm(q[:, adr + 3:adr + 7], axis=1, keepdims=True)
    return m, q


def warp_counts(options=None):
    """Contacts per world that MuJoCo-Warp finds for the states with these solver options."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from ars.world.physics.core.assembly import configure_mjwarp
    m, q = states()
    d = mujoco.MjData(m)
    mw = mjw.put_model(m)
    configure_mjwarp(mw, options)
    dw = mjw.put_data(m, d, nworld=WORLDS, nconmax=16, njmax=64)
    dw.qpos.assign(wp.array(q.astype(np.float32), dtype=float))
    mjw.kinematics(mw, dw)
    mjw.com_pos(mw, dw)
    mjw.collision(mw, dw)
    n = int(dw.nacon.numpy()[0])
    return np.bincount(dw.contact.worldid.numpy()[:n], minlength=WORLDS)


class BoxBoxContact(unittest.TestCase):
    def test_mujoco_c_reference(self):
        import mujoco
        m, q = states()
        d = mujoco.MjData(m)
        for qpos in q[:64]:
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            self.assertEqual(d.ncon, 4)
            self.assertTrue(all(-25e-6 < c.dist < -15e-6 for c in d.contact[:d.ncon]), 'the top box rests ~20 um deep')

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_ars_default_keeps_the_contacts(self):
        counts = warp_counts()
        self.assertTrue((counts == 4).all(), dict(zip(*np.unique(counts, return_counts=True))))

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_convex_path_matches_on_mjwarp_41(self):
        # MuJoCo-Warp 3.15 got these wrong on the convex path (fixture state 0 contacts, near-copies mostly 8). 4.1 gives
        # 4 everywhere (RTX PRO 5000, 1024/1024 worlds). MJWARP_DEFAULT_DISABLE stays until the bounce rows are re-measured.
        from ars.base.contracts.scene.solver import SolverOptions
        counts = warp_counts(SolverOptions(boxbox_ccd=True))
        self.assertTrue((counts == 4).all(), dict(zip(*np.unique(counts, return_counts=True))))

    def test_spurious_reference(self):
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(SPURIOUS))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.assertEqual(d.ncon, 4)
        self.assertTrue(all(0 < -c.dist < .002 for c in d.contact[:d.ncon]), [c.dist for c in d.contact[:d.ncon]])

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_boxbox_contact_depths_match_mujoco_c(self):
        import mujoco
        import mujoco_warp as mjw
        from ars.world.physics.core.assembly import configure_mjwarp
        m = mujoco.MjModel.from_xml_path(str(SPURIOUS))
        mw = mjw.put_model(m)
        configure_mjwarp(mw, None)
        dw = mjw.put_data(m, mujoco.MjData(m), nconmax=16, njmax=64)
        mjw.kinematics(mw, dw)
        mjw.com_pos(mw, dw)
        mjw.collision(mw, dw)
        depth = -dw.contact.dist.numpy()[:int(dw.nacon.numpy()[0])]
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.assertEqual(len(depth), 4)
        np.testing.assert_allclose(np.sort(depth), np.sort(-d.contact.dist), atol=1e-6, rtol=0)

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_h05_boxbox_depth(self):
        import mujoco
        import mujoco_warp as mjw
        from scipy.spatial.transform import Rotation
        from ars.world.physics.core.assembly import configure_mjwarp

        with np.load(FIXTURE.with_name('mjwarp_boxbox_h05.npz')) as pose:
            sizes, positions, rotations = (pose[k] for k in ('geom_size', 'geom_xpos', 'geom_xmat'))
        bodies = ''.join(f'<body><freejoint/><geom type="box" size="{x} {y} {z}"/></body>' for x, y, z in sizes)
        m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')
        d = mujoco.MjData(m)
        mw = mjw.put_model(m)
        configure_mjwarp(mw, None)
        dw = mjw.put_data(m, d, nconmax=16, njmax=64)
        q = d.qpos.reshape(2, 7)
        q[:, 3:] = Rotation.from_matrix(rotations.reshape(2, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
        for offset in (-2, -1, 0, 1, 2):
            with self.subTest(height_um=offset):
                pos = positions.copy()
                pos[1, 2] += offset * 1e-6
                q[:, :3] = pos
                mujoco.mj_forward(m, d)
                dw.qpos.assign(d.qpos[None, :].astype(np.float32))
                mjw.kinematics(mw, dw)
                mjw.com_pos(mw, dw)
                # Collide in the recorded frame. MuJoCo-Warp 4.1 keeps geom orientations as quaternions (wxyz).
                dw.geom_xpos.assign(pos.reshape(1, 2, 3))
                dw.geom_xquat.assign(q[None, :, 3:].astype(np.float32))
                mjw.collision(mw, dw)
                n = int(dw.nacon.numpy()[0])
                self.assertEqual(n, 4)
                self.assertAlmostEqual(dw.contact.dist.numpy()[:n].min(), d.contact.dist.min(), delta=1e-6)

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), 'CUDA lane only')
    def test_compiled_scene_gets_the_default(self):
        import mujoco
        import mujoco_warp
        from ars.base.records.artifacts import RunContext
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene
        bit = int(mujoco_warp.DisableBit.NATIVECCD)
        base = dict(schema_version=1, solver='mujoco', bodies=[dict(name='block', position=[0, 0, .1], half_extents=[.05, .05, .05])])
        for options, expected in (({}, bit), ({'solver_options': {'boxbox_ccd': True}}, 0)):
            ctx = RunContext.create(task_id='boxbox-default', candidate_commit='0' * 40)
            e = compile_scene(SceneConfig.from_dict({**base, **options}), device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
            try:
                self.assertEqual(int(e.solver.mjw_model.opt.disableflags) & bit, expected, options)
                self.assertEqual(int(e.solver.mj_model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD), 0,
                                 'the host MuJoCo model keeps MuJoCo C defaults')
            finally:
                e.close()

    def test_contract(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.contracts.scene.solver import SolverOptions
        with self.assertRaises(ValueError):
            SolverOptions(boxbox_ccd=1)
        with self.assertRaises(ValueError):
            SolverOptions(boxbox_ccd=True, disable=('nativeccd',))
        base = dict(schema_version=1, bodies=[dict(name='block', position=[0, 0, 1], half_extents=[.1, .1, .1])], solver='mujoco')
        self.assertNotIn('solver_options', SceneConfig.from_dict(base).to_dict())  # default: field absent, identity unchanged
        self.assertIs(SceneConfig.from_dict({**base, 'solver_options': {'boxbox_ccd': True}}).to_dict()['solver_options']['boxbox_ccd'], True)


if __name__ == '__main__':
    unittest.main()
