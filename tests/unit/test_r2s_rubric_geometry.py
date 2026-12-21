import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import trimesh

from ars.agent_workflows_verified.checks import mj, static, video


class RubricGeometry(unittest.TestCase):
    def test_shared_box_faces_are_internal(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="box" size=".01 .01 .01"/>'
                                               '<geom type="box" size=".01 .01 .01" pos=".02 0 0"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        points = mj._exposed_samples(model, data, [0, 1], [0, 1], 1e-5)
        self.assertGreater(len(points), 0)
        self.assertFalse(np.any(np.isclose(points[:, 0], .01, atol=1e-12, rtol=0)))

    def test_convex_and_indented_mesh_volumes(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        with patch("ars.agent_workflows_verified.checks.model.geom_local_mesh",
                   return_value=(mesh.vertices, mesh.faces)):
            self.assertLess(static._volume_deficit(None, 0), .001)
            mesh.vertices[0] *= .2
            self.assertGreater(static._volume_deficit(None, 0), .001)

    def test_visible_frame_below_minimum_fails_shape(self):
        measure = dict(iou=[.80, .36], invalid=[], missing=[])
        row = video._shape(SimpleNamespace(th=lambda item, key: .37), dict(target="mug", measure=measure))
        self.assertEqual((row["target"], row["verdict"]), ("mug", "fail"))

    def test_only_free_rolling_colliders_need_friction(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="toy"><freejoint/>'
                 '<geom name="wheel" type="cylinder" size=".02 .01"/><geom type="box" size=".01 .01 .01"/>'
                 '</body></worldbody></mujoco>')
        row = static._rolling_friction(model, "toy")
        self.assertEqual(row["measure"]["missing_rolling_friction"], [{"body": "toy", "geom": "wheel"}])
        model.geom_condim[0] = 6
        model.geom_friction[0, 2] = 0
        self.assertEqual(static._rolling_friction(model, "toy")["verdict"], "fail")
        model.geom_friction[0, 2] = .001
        self.assertEqual(static._rolling_friction(model, "toy")["verdict"], "pass")

    def test_exposed_samples_builds_convex_hull_once_per_mesh_collider(self):
        from scipy.spatial import ConvexHull as RealHull
        from ars.world.assets.mjcf import surface as mj_surface

        # Two adjacent 0.12 m boxes as meshes: >2048 samples per mesh (>2 batches of 1024 points) so batching runs.
        mesh = trimesh.creation.box(extents=[0.12, 0.12, 0.12])
        verts = " ".join(f"{v[0]} {v[1]} {v[2]}" for v in mesh.vertices)
        faces = " ".join(f"{f[0]} {f[1]} {f[2]}" for f in mesh.faces)
        xml = (f'<mujoco><asset><mesh name="b0" vertex="{verts}" face="{faces}"/>'
               f'<mesh name="b1" vertex="{verts}" face="{faces}"/></asset>'
               '<worldbody><geom type="mesh" mesh="b0" pos="0 0 0"/>'
               '<geom type="mesh" mesh="b1" pos="0.12 0 0"/></worldbody></mujoco>')
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        calls = []

        def counting_hull(*args, **kwargs):
            calls.append(1)
            return RealHull(*args, **kwargs)

        with patch("scipy.spatial.ConvexHull", side_effect=counting_hull):
            pts = mj_surface.exposed_samples(model, data, [0, 1], [0, 1], 1e-5)

        # Two distinct mesh colliders -> at most 2 ConvexHull builds across all 1024-point batches.
        self.assertEqual(len(calls), 2)
        self.assertGreater(len(pts), 4096)
        self.assertFalse(np.any(np.isclose(pts[:, 0], 0.06, atol=1e-12, rtol=0)))
        # Bit-identical to uncached inside_geom evaluation.
        points, normals, owners = mj_surface.sample_geoms(model, data, [0, 1], 0.002)
        outside = points + 1e-5 * normals
        keep = np.ones(len(points), dtype=bool)
        for g in (0, 1):
            cand = np.flatnonzero(keep & (owners != g) &
                                  (np.max(np.abs(outside - data.geom_xpos[g]), axis=1) <= model.geom_rbound[g]))
            keep[cand] = ~mj_surface.inside_geom(model, data, g, outside[cand])
        np.testing.assert_array_equal(pts, points[keep])
