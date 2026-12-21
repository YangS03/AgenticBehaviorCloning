"""MuJoCo flex row bound (world.physics.backends.mujoco.flex_rows): a non-interpolated flex gets the constraint-row
support of its elements instead of MuJoCo-Warp's nv; interpolated flexes and models without flexes keep MuJoCo-Warp's
value. The bound holds for every row MuJoCo C builds while a box lies on a cable resting on a table."""
import unittest

ROPE = """<mujoco><option jacobian="sparse" timestep="0.002"/><worldbody>
 <geom type="box" size=".3 .3 .1"/>
 <body name="knife" pos="0 0 .14"><freejoint/><geom type="box" size=".01 .04 .02" density="2000"/></body>
 <flexcomp name="rope" type="grid" count="12 1 1" spacing=".04 .04 .04" dim="1" radius=".005" pos="-.22 0 .106"
           mass=".05"><edge equality="true"/></flexcomp>
</worldbody></mujoco>"""

SOLID = """<mujoco><worldbody><geom type="box" size=".3 .3 .1"/>
 <flexcomp name="soft" type="grid" count="4 4 4" spacing=".05 .05 .05" dim="3" radius=".001" pos="0 0 .3"
           dof="trilinear"/></worldbody></mujoco>"""

BOXES = """<mujoco><worldbody><geom type="box" size=".3 .3 .1"/>
 <body pos="0 0 .3"><freejoint/><geom type="box" size=".05 .05 .05"/></body></worldbody></mujoco>"""


class FlexRows(unittest.TestCase):
    def setUp(self):
        try:
            import mujoco
            import mujoco_warp  # noqa: F401
        except ImportError as exc:
            self.skipTest(f'mujoco_warp unavailable: {exc}')
        self.mujoco = mujoco

    def test_cable_bound_is_element_support_and_holds(self):
        from ars.world.physics.backends.mujoco.flex_rows import flex_row_bound
        mujoco = self.mujoco
        m = mujoco.MjModel.from_xml_string(ROPE)
        bound = flex_row_bound(m)
        # knife free joint (6) + two vertices of one element (3 slide dofs each); MuJoCo-Warp would use nv (42).
        self.assertEqual((m.nv, bound), (42, 12))
        d = mujoco.MjData(m)
        widest = 0
        for _ in range(300):
            mujoco.mj_step(m, d)
            if d.nefc:
                widest = max(widest, int(d.efc_J_rownnz[:d.nefc].max()))
        self.assertGreater(d.ncon, 0)
        self.assertGreater(widest, 6)        # some row spans the knife and the rope
        self.assertLessEqual(widest, bound)

    def test_interpolated_and_flexless_models_keep_mujoco_warp_value(self):
        from ars.world.physics.backends.mujoco.flex_rows import flex_row_bound
        self.assertIsNone(flex_row_bound(self.mujoco.MjModel.from_xml_string(SOLID)))
        self.assertIsNone(flex_row_bound(self.mujoco.MjModel.from_xml_string(BOXES)))

    def test_upstream_fingerprint(self):
        # A MuJoCo-Warp upgrade that changes put_model's row bound must re-verify this module.
        import hashlib
        import inspect
        from mujoco_warp._src import io
        from ars.world.physics.backends.mujoco import flex_rows
        digest = hashlib.sha256(inspect.getsource(io._max_efc_J_rownnz).encode()).hexdigest()
        self.assertEqual(digest, flex_rows.SOURCE_SHA256)


if __name__ == '__main__':
    unittest.main()
