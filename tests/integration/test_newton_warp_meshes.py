"""newton_warp (Newton's tiled camera) draws the render-only display meshes and decoded RGB mesh textures."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

DEVICE = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu')
TEXTURE = np.stack([np.repeat(np.arange(0, 256, 16, dtype=np.uint8)[:, None], 16, axis=1),
                    np.full((16, 16), 200, np.uint8), np.full((16, 16), 40, np.uint8)], axis=2)  # RGB, no alpha


def write_scene(root):
    """MJCF with an RGB-textured OBJ quad (``map_Kd`` PNG without alpha) and a lathe cup OBJ without ``vn``."""
    import trimesh
    from PIL import Image
    meshes = root / 'meshes'
    meshes.mkdir(parents=True)
    Image.fromarray(TEXTURE, 'RGB').save(meshes / 'checker.png')
    (meshes / 'quad.mtl').write_text('newmtl paint\nKd 1 1 1\nmap_Kd checker.png\n', encoding='ascii')
    (meshes / 'quad.obj').write_text('mtllib quad.mtl\nv -.5 -.5 0\nv .5 -.5 0\nv .5 .5 0\nv -.5 .5 0\n'
                                     'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl paint\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n',
                                     encoding='ascii')
    cup = trimesh.creation.revolve(np.array([[0., 0.], [.4, 0.], [.4, 1.], [.35, 1.], [.35, .1], [0., .1]]), sections=48)
    (meshes / 'cup.obj').write_text('\n'.join(['v %.7g %.7g %.7g' % tuple(v) for v in cup.vertices]
                                              + ['f %d %d %d' % tuple(f + 1) for f in cup.faces]) + '\n', encoding='ascii')
    (root / 'scene.xml').write_text(
        '<mujoco><compiler meshdir="meshes"/><asset><mesh name="quad" file="quad.obj"/><mesh name="cup" file="cup.obj"/>'
        '</asset><worldbody><geom name="quad" type="mesh" mesh="quad" contype="0" conaffinity="0"/>'
        '<geom name="cup" type="mesh" mesh="cup" pos="3 0 0" contype="0" conaffinity="0"/></worldbody></mujoco>',
        encoding='ascii')
    return root / 'scene.xml'


def top_down(x, height=100., size=64, fov_width=1.):
    """(calibration, world_from_optical) of a near-orthographic camera looking straight down at (x, 0)."""
    f = size * height / fov_width
    optical = np.eye(4)
    optical[:3, :3] = np.diag([1., -1., -1.])
    optical[:3, 3] = (x, 0., height)
    return (f, f, (size - 1) / 2, (size - 1) / 2), optical


class NewtonWarpMeshes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import newton
        cls.tmp = Path(tempfile.mkdtemp())
        cls.xml = write_scene(cls.tmp)
        cls.model = cls.load()
        labels = [label.rsplit('/', 1)[-1] for label in cls.model.shape_label]
        cls.quad, cls.cup = labels.index('quad'), labels.index('cup')
        cls.state = cls.model.state()
        newton.eval_fk(cls.model, cls.model.joint_q, cls.model.joint_qd, cls.state)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    @classmethod
    def load(cls):
        import newton
        builder = newton.ModelBuilder()
        builder.add_mjcf(str(cls.xml))
        return builder.finalize(device=DEVICE)

    def renderer(self, model=None):
        from ars.world.render.newton_warp.tiled import NewtonTiledRenderer
        renderer = NewtonTiledRenderer(model or self.model)
        self.addCleanup(renderer.close)
        return renderer

    def normals(self, sensor, x, size=64):
        """World hit normals and shape ids of a top-down view through ``sensor``."""
        import warp as wp
        from ars.world.render.cameras import xform_from_matrix
        from ars.world.render.poses import optical_to_back
        (fx, fy, cx, cy), optical = top_down(x, size=size)
        rays = sensor.compute_camera_rays_pinhole(size, size, device=self.model.device, focal_length=1., horizontal_aperture=size / fx,
                                                        vertical_aperture=size / fy)
        transform = wp.array(xform_from_matrix(optical_to_back(optical)).astype(np.float32).reshape(1, 7),
                             dtype=wp.transformf, device=self.model.device)
        normal = sensor.allocate_image_normal(1, size, size)
        index = sensor.allocate_image_shape_index(1, size, size)
        sensor.update(self.state, camera_transforms=transform, camera_rays=rays, normal_image=normal,
                      shape_index_image=index)
        return normal.numpy()[0].reshape(-1, 3), index.numpy()[0].reshape(-1)

    def test_contract_fallback_rgb_depth_and_physics_unchanged(self):
        import newton
        import trimesh
        from contextlib import nullcontext
        from types import SimpleNamespace
        from ars.world.physics.core.render_export import export_render_scene
        from ars.world.render.newton_warp.tiled import NewtonTiledRenderer
        builder = newton.ModelBuilder()
        mesh = trimesh.creation.box(extents=(.6, .6, .6))
        source = newton.Mesh(mesh.vertices, mesh.faces.flatten())
        body = builder.add_body(label='passive_object/link')
        builder.add_shape_mesh(body, mesh=source, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
        other = builder.add_body(label='unit/other')
        builder.add_shape_box(other, hx=.3, hy=.3, hz=.3, cfg=newton.ModelBuilder.ShapeConfig(is_visible=True))
        builder.add_shape_box(other, hx=.9, hy=.9, hz=.9, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
        site = builder.add_shape_box(body, hx=.9, hy=.9, hz=.9, cfg=newton.ModelBuilder.ShapeConfig(is_visible=True))
        model = builder.finalize(device=DEVICE)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        execution = SimpleNamespace(model=model, model_bindings=[SimpleNamespace(instance='unit', sites={'marker': site}, render_materials={}, render_srgb=())],
                                    render_materials={}, render_srgb=(), read_state=nullcontext)
        description = export_render_scene(execution)
        self.assertEqual([s.visual for s in description.shapes], [True, True, False])
        fields = ('shape_flags', 'body_mass', 'body_inertia', 'shape_transform', 'shape_source_ptr',
                  'bvh_shape_enabled', 'bvh_shape_world_transforms', 'joint_q', 'joint_qd')
        before = {name: getattr(model, name).numpy().copy() for name in fields}
        poses = state.body_q.numpy().copy()
        # Isolate the fallback link in the left image and the explicit visual in the right.
        poses[0, 0], poses[1, 0] = -2., 2.
        state.body_q.assign(poses)
        renderer = NewtonTiledRenderer(model, description)
        self.addCleanup(renderer.close)
        renderer.refit(state)
        calibration, optical = top_down(-2., height=3., fov_width=2.)
        result = renderer.render(state, 64, 64, calibration, optical)
        self.assertGreater(np.count_nonzero(result['depth']), 100)
        self.assertGreater(np.ptp(result['rgb'].astype(int)), 10)
        self.assertAlmostEqual(float(result['depth'][32, 32]), 2.7, places=3)
        calibration, optical = top_down(2., height=3., fov_width=2.)
        explicit = renderer.render(state, 64, 64, calibration, optical)
        self.assertAlmostEqual(float(explicit['depth'][32, 32]), 2.7, places=3)
        self.assertLess(np.count_nonzero(explicit['depth']), 1000)
        for name in fields:
            np.testing.assert_array_equal(getattr(model, name).numpy(), before[name])
        np.testing.assert_array_equal(state.body_q.numpy(), poses)

    def test_rgb_map_kd_texture_renders_like_rgba(self):
        source = self.model.shape_source[self.quad]
        self.assertEqual(np.asarray(source.texture).shape, (16, 16, 3))  # Newton keeps the decoded RGB pixels
        calibration, optical = top_down(0., fov_width=.9)
        rgb = self.renderer().render(self.state, 64, 64, calibration, optical, depth=False)['rgb']
        reds = rgb[8:56, 32, 0].astype(int)
        self.assertGreater(reds.max() - reds.min(), 100)  # the texture's red ramp, not a flat colour
        self.assertGreater(rgb[8:56, 8:56, 1].mean(), rgb[8:56, 8:56, 2].mean() + 60)
        self.assertEqual(np.asarray(source.texture).shape, (16, 16, 3))  # the model's mesh is untouched
        rgba = self.load()
        rgba.shape_source[self.quad].texture = np.concatenate([TEXTURE, np.full((16, 16, 1), 255, np.uint8)], axis=2)
        same = self.renderer(rgba).render(self.state, 64, 64, calibration, optical, depth=False)['rgb']
        np.testing.assert_array_equal(rgb, same)

    def test_camera_traces_crease_normals_of_vn_less_mesh(self):
        from newton.sensors import SensorCamera
        from ars.world.render.scene import display_mesh
        from types import SimpleNamespace
        source = self.model.shape_source[self.cup]
        loaded = np.array(source.normals)
        renderer = self.renderer()
        copy = renderer.render_model.shape_source[self.cup]
        _, indices, normals, mapping = display_mesh(self.model.shape_source, SimpleNamespace(index=self.cup))
        self.assertIsNotNone(mapping)
        self.assertIsNot(copy, source)
        np.testing.assert_array_equal(copy.normals, normals)
        np.testing.assert_array_equal(copy.indices, indices.astype(np.int32))
        np.testing.assert_array_equal(source.normals, loaded)  # physics keeps the mesh as loaded
        self.assertEqual(renderer.render_model.shape_source_ptr.numpy()[self.quad], self.model.shape_source_ptr.numpy()[self.quad])
        self.assertNotEqual(renderer.render_model.shape_source_ptr.numpy()[self.cup], self.model.shape_source_ptr.numpy()[self.cup])
        # Seen from (nearly orthographically) above, the cup shows its flat rim and floor: hit normals point up,
        # apart from a sub-pixel sliver of inner wall.
        shown, ids = self.normals(renderer.sensor, 3.)
        cup = ids == self.cup
        self.assertGreater(cup.sum(), 1000)
        self.assertGreater(np.mean(shown[cup][:, 2] > .999), .97)
        # Newton's own meshes average normals across the rims, so the same view leans there.
        raw = SensorCamera(self.model, load_textures=False)
        leaning, ids = self.normals(raw, 3.)
        self.assertGreater(np.mean(leaning[ids == self.cup][:, 2] < .9), .15)


if __name__ == '__main__':
    unittest.main()
