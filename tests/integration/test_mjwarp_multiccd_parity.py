"""CPU/CUDA parity for MuJoCo-Warp multiccd across box/mesh/cylinder pairs.

MuJoCo-Warp 4.1.0 multiccd matched any candidate face with dot(face, dir) > MINVAL in
_aligned_face_edge and clipped cylinders through the witness rim point instead of the side line
facing the other face. For a box or mesh gripper pad touching a cylinder side, CUDA returned two
contacts with the pad side-face normal (+-x) instead of MuJoCo C single radial contact, inflating
summed normal force (375-600 N vs 140 N) and friction.

ARS backports the MuJoCo-Warp 4.2.0 fix (5a396bcc0a: FACE_TOL alignment + _cylinder_edge) via
ars.world.physics.backends.mujoco.mjwarp_multiccd in configure_mjwarp on 4.1.0. This test verifies
normal direction, contact count, penetration depth, and summed normal force against MuJoCo C for
box-cylinder, box-box, box-mesh, mesh-mesh, and mesh-cylinder pairs.
"""
import math
import os
import unittest
from unittest.mock import patch

import numpy as np

DEVICE = os.environ.get("ARS_TEST_DEVICE", "cpu")
CUDA_LANE = DEVICE != "cpu"


def cuda_available():
    import warp as wp
    wp.init()
    return wp.get_cuda_device_count() > 0


def _box_mesh_vertices(hx, hy, hz):
    verts = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            for sz in (-hz, hz):
                verts.append(f"{sx:.6f} {sy:.6f} {sz:.6f}")
    return " ".join(verts)


def _cylinder_mesh_vertices(radius, halflen, segments=16):
    verts = []
    for z in (-halflen, halflen):
        for k in range(segments):
            ang = 2.0 * math.pi * k / segments
            verts.append(f"{radius * math.cos(ang):.6f} {radius * math.sin(ang):.6f} {z:.6f}")
    return " ".join(verts)


def _xml_box_cyl_pinch(dx=0.0, yaw_deg=0.0):
    # Saved Franka pad vs cylinder hold pose (duo125-cyl-cpu3), optionally perturbed laterally / in yaw.
    rad = math.radians(yaw_deg)
    cy, sy = math.cos(0.5 * rad), math.sin(0.5 * rad)
    bw, bx, by, bz = -0.000382791, 0.999999839, 0.000016100, -0.000419683
    qw = cy * bw - sy * bz
    qx = cy * bx - sy * by
    qy = cy * by + sy * bx
    qz = cy * bz + sy * bw
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qstr = f"{qw/n:.9f} {qx/n:.9f} {qy/n:.9f} {qz/n:.9f}"
    px = 0.715381126 + dx
    return f"""<mujoco>
  <option timestep="0.00125" gravity="0 0 0" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="pad" type="box" size="0.003000 0.002000 0.003000" pos="{px:.9f} -0.034438838 0.194353606" quat="{qstr}"/>
    <body name="obj" pos="0.709850212 0.000214629 0.158112966" quat="0.999999844 0.000383499 0.000405683 0.000007761">
      <freejoint/>
      <geom name="cyl" type="cylinder" size="0.033000 0.060000" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_mesh_cyl_pinch():
    verts = _box_mesh_vertices(0.003, 0.002, 0.003)
    return f"""<mujoco>
  <option timestep="0.00125" gravity="0 0 0" cone="elliptic" impratio="10"/>
  <asset><mesh name="pad_mesh" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="pad" type="mesh" mesh="pad_mesh" pos="0.715381126 -0.034438838 0.194353606" quat="-0.000382791 0.999999839 0.000016100 -0.000419683"/>
    <body name="obj" pos="0.709850212 0.000214629 0.158112966" quat="0.999999844 0.000383499 0.000405683 0.000007761">
      <freejoint/>
      <geom name="cyl" type="cylinder" size="0.033000 0.060000" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_cyl_upright_on_box():
    return """<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="table" type="box" size="0.3 0.3 0.02" pos="0 0 -0.02"/>
    <body name="cyl_body" pos="0 0 0.0598">
      <freejoint/>
      <geom name="cyl" type="cylinder" size="0.033 0.060" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_cyl_horizontal_on_box():
    return """<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="table" type="box" size="0.3 0.3 0.02" pos="0 0 -0.02"/>
    <body name="cyl_body" pos="0 0 0.0328" quat="0.70710678 0 0.70710678 0">
      <freejoint/>
      <geom name="cyl" type="cylinder" size="0.033 0.060" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_box_box_rest():
    return """<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="table" type="box" size="0.3 0.3 0.02" pos="0 0 -0.02"/>
    <body name="blk" pos="0 0 0.0398">
      <freejoint/>
      <geom name="box" type="box" size="0.04 0.04 0.04" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_box_mesh_rest():
    verts = _box_mesh_vertices(0.05, 0.04, 0.02)
    return f"""<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset><mesh name="slab" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="table" type="box" size="0.3 0.3 0.02" pos="0 0 -0.02"/>
    <body name="blk" pos="0 0 0.0198">
      <freejoint/>
      <geom name="slab" type="mesh" mesh="slab" mass="0.4"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_box_mesh_pinch():
    # Circumscribed 16-gon cylinder mesh pinched by the box pad (shifted +1 mm in +y so the corner penetrates).
    verts = _cylinder_mesh_vertices(0.033 / math.cos(math.pi / 16.0), 0.060, segments=16)
    return f"""<mujoco>
  <option timestep="0.00125" gravity="0 0 0" cone="elliptic" impratio="10"/>
  <asset><mesh name="cyl_mesh" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="pad" type="box" size="0.003000 0.002000 0.003000" pos="0.715381126 -0.034000000 0.194353606" quat="-0.000382791 0.999999839 0.000016100 -0.000419683"/>
    <body name="obj" pos="0.709850212 0.000214629 0.158112966" quat="0.999999844 0.000383499 0.000405683 0.000007761">
      <freejoint/>
      <geom name="cyl" type="mesh" mesh="cyl_mesh" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_mesh_mesh_rest():
    table_v = _box_mesh_vertices(0.3, 0.3, 0.02)
    slab_v = _box_mesh_vertices(0.05, 0.04, 0.02)
    return f"""<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset>
    <mesh name="table_m" vertex="{table_v}"/>
    <mesh name="slab_m" vertex="{slab_v}"/>
  </asset>
  <worldbody>
    <geom name="table" type="mesh" mesh="table_m" pos="0 0 -0.02"/>
    <body name="blk" pos="0 0 0.0198">
      <freejoint/>
      <geom name="slab" type="mesh" mesh="slab_m" mass="0.4"/>
    </body>
  </worldbody>
</mujoco>"""


def _xml_cyl_upright_on_mesh():
    table_v = _box_mesh_vertices(0.3, 0.3, 0.02)
    return f"""<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset><mesh name="table_m" vertex="{table_v}"/></asset>
  <worldbody>
    <geom name="table" type="mesh" mesh="table_m" pos="0 0 -0.02"/>
    <body name="cyl_body" pos="0 0 0.0598">
      <freejoint/>
      <geom name="cyl" type="cylinder" size="0.033 0.060" mass="0.35"/>
    </body>
  </worldbody>
</mujoco>"""


def _eval_cpu(xml, steps=0):
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(steps):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    normals = np.array([c.frame[:3] for c in d.contact[:d.ncon]], dtype=np.float64).reshape(-1, 3)
    dists = np.array([c.dist for c in d.contact[:d.ncon]], dtype=np.float64)
    force_sum = 0.0
    for i in range(d.ncon):
        w = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, w)
        force_sum += float(w[0])
    return dict(ncon=int(d.ncon), normals=normals, dists=dists, force_sum=force_sum)


def _eval_cuda(xml, steps=0, options=None):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from ars.world.physics.probes.contact_kernels import contact_wrenches
    from ars.world.physics.core.assembly import configure_mjwarp

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    configure_mjwarp(mw, options)
    dw = mjw.put_data(m, d, nconmax=32, njmax=128)
    mjw.forward(mw, dw)
    for _ in range(steps):
        mjw.step(mw, dw)
    mjw.forward(mw, dw)
    n = int(dw.nacon.numpy()[0])
    normals = dw.contact.frame.numpy()[:n].reshape(n, 9)[:, :3].astype(np.float64)
    dists = dw.contact.dist.numpy()[:n].astype(np.float64)
    out = wp.zeros(32, dtype=wp.spatial_vector)
    c = dw.contact
    wp.launch(
        contact_wrenches,
        dim=32,
        inputs=[mw.opt.cone, c.frame, c.friction, c.dim, c.efc_address, c.worldid, c.adhesion,
                dw.efc.force, dw.nacon, dw.overflow, 0],
        outputs=[out],
    )
    force_sum = float(np.sum(out.numpy()[:n, 0])) if n > 0 else 0.0
    return dict(ncon=n, normals=normals, dists=dists, force_sum=force_sum)


def _max_normal_angle_deg(n_cpu, n_cuda):
    if len(n_cpu) == 0:
        return 0.0
    signed = np.clip(n_cpu @ n_cuda.T, -1.0, 1.0)
    best = signed.max(axis=1)
    return float(np.degrees(np.arccos(np.clip(best, -1.0, 1.0))).max())


class MultiCCDParity(unittest.TestCase):
    def test_fingerprint_matches_410(self):
        import mujoco_warp
        ver = getattr(mujoco_warp, "__version__", None)
        if ver != "4.1.0":
            self.skipTest(f"backport is for mujoco_warp 4.1.0, found {ver}")
        from ars.world.physics.backends.mujoco import mjwarp_multiccd
        mjwarp_multiccd.install()
        self.assertTrue(mjwarp_multiccd.installed())
        mjwarp_multiccd.install()  # idempotent
        self.assertTrue(mjwarp_multiccd.installed())

    def test_fingerprint_mismatch_raises(self):
        from ars.world.physics.backends.mujoco import mjwarp_multiccd
        with patch.object(mjwarp_multiccd, "installed", return_value=False), \
             patch("inspect.getsource", return_value="def changed(): pass\n"):
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                mjwarp_multiccd.install()

    def test_mujoco_c_references(self):
        pinch = _eval_cpu(_xml_box_cyl_pinch())
        self.assertEqual(pinch["ncon"], 1)
        np.testing.assert_allclose(pinch["normals"][0], [0.0735, -0.9973, -0.0008], atol=2e-4)
        self.assertAlmostEqual(pinch["dists"][0] * 1e3, -0.2777, places=3)

        self.assertEqual(_eval_cpu(_xml_cyl_upright_on_box(), steps=40)["ncon"], 4)
        self.assertEqual(_eval_cpu(_xml_cyl_horizontal_on_box(), steps=40)["ncon"], 2)
        self.assertEqual(_eval_cpu(_xml_box_box_rest(), steps=40)["ncon"], 4)
        self.assertEqual(_eval_cpu(_xml_box_mesh_rest(), steps=40)["ncon"], 4)
        self.assertGreater(_eval_cpu(_xml_box_mesh_pinch())["ncon"], 0)
        self.assertEqual(_eval_cpu(_xml_mesh_mesh_rest(), steps=40)["ncon"], 4)
        self.assertEqual(_eval_cpu(_xml_mesh_cyl_pinch())["ncon"], 1)
        self.assertEqual(_eval_cpu(_xml_cyl_upright_on_mesh(), steps=40)["ncon"], 4)

    def _assert_pair_parity(self, name, xml, steps=0, options=None, angle_tol_deg=0.5, depth_tol_mm=0.02, force_rtol=0.02):
        cpu = _eval_cpu(xml, steps=steps)
        gpu = _eval_cuda(xml, steps=steps, options=options)
        with self.subTest(pair=name):
            self.assertGreater(cpu["ncon"], 0, f"{name}: fixture must have contacts")
            self.assertEqual(gpu["ncon"], cpu["ncon"], f"{name}: count cpu={cpu['ncon']} cuda={gpu['ncon']}")
            angle = _max_normal_angle_deg(cpu["normals"], gpu["normals"])
            self.assertLessEqual(angle, angle_tol_deg, f"{name}: normal angle {angle:.3f} deg > {angle_tol_deg}")
            depth_err_mm = float(np.max(np.abs(np.sort(cpu["dists"]) - np.sort(gpu["dists"])))) * 1e3 if cpu["ncon"] else 0.0
            self.assertLessEqual(depth_err_mm, depth_tol_mm, f"{name}: depth err {depth_err_mm:.4f} mm > {depth_tol_mm}")
            if cpu["force_sum"] > 0.1:
                rel = abs(gpu["force_sum"] - cpu["force_sum"]) / cpu["force_sum"]
                self.assertLessEqual(rel, force_rtol,
                                     f"{name}: force cpu={cpu['force_sum']:.3f} N cuda={gpu['force_sum']:.3f} N (rel {rel:.4f})")

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), "CUDA lane only")
    def test_box_cylinder_parity(self):
        for dx, yaw in ((0.0, 0.0), (0.001, 0.0), (-0.001, 0.0), (0.0, 2.0), (0.0, -3.0)):
            self._assert_pair_parity(f"box-cyl-pinch(dx={dx},yaw={yaw})", _xml_box_cyl_pinch(dx, yaw), steps=0)
        self._assert_pair_parity("box-cyl-upright", _xml_cyl_upright_on_box(), steps=40)
        self._assert_pair_parity("box-cyl-horizontal", _xml_cyl_horizontal_on_box(), steps=40)

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), "CUDA lane only")
    def test_box_box_parity(self):
        from ars.base.contracts.scene.solver import SolverOptions
        self._assert_pair_parity("box-box-default", _xml_box_box_rest(), steps=40, options=None)
        self._assert_pair_parity("box-box-ccd", _xml_box_box_rest(), steps=40, options=SolverOptions(boxbox_ccd=True))

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), "CUDA lane only")
    def test_box_mesh_and_mesh_mesh_and_mesh_cyl_parity(self):
        self._assert_pair_parity("box-mesh-rest", _xml_box_mesh_rest(), steps=40)
        self._assert_pair_parity("box-mesh-pinch", _xml_box_mesh_pinch(), steps=0)
        self._assert_pair_parity("mesh-mesh-rest", _xml_mesh_mesh_rest(), steps=40)
        self._assert_pair_parity("mesh-cyl-pinch", _xml_mesh_cyl_pinch(), steps=0)
        self._assert_pair_parity("mesh-cyl-upright", _xml_cyl_upright_on_mesh(), steps=40)

    @unittest.skipIf(not CUDA_LANE or not cuda_available(), "CUDA lane only")
    def test_compile_scene_installs_backport(self):
        import mujoco_warp
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.records.artifacts import RunContext
        from ars.world.physics.backends.mujoco import mjwarp_multiccd
        from ars.world.scene.compiler import compile_scene

        ctx = RunContext.create(task_id="multiccd-parity", candidate_commit="0" * 40)
        scene = SceneConfig.from_dict(dict(
            schema_version=1,
            solver="mujoco",
            bodies=[dict(name="block", position=[0, 0, 0.1], half_extents=[0.05, 0.05, 0.05])],
        ))
        e = compile_scene(scene, device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        try:
            if getattr(mujoco_warp, "__version__", None) == "4.1.0":
                self.assertTrue(mjwarp_multiccd.installed())
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
