"""ars.render-scene.v1: world.physics.core.render_export builds it, world.render.scene caches it per (generation,
environment_version), and every consumer reads static shape facts from it.

On the robot fixtures the selection rule must stay the one render.scene.display_shapes had before the export moved
to physics/ (``legacy_display_shapes`` below is that function verbatim); since then MJCF colliders in groups 0-2
on bodies with visual geoms are also shown, and colliders in groups 3-5 are never a display fallback
(test_mjcf_colliders_drawn_like_mujoco, ``without_hidden_fallbacks``). A cached scene reads nothing back from the
device."""
from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def legacy_display_shapes(execution):
    import newton
    model = execution.model
    sites = {index for b in execution.model_bindings for index in b.sites.values()}
    labels = list(model.shape_label)
    types = model.shape_type.numpy().tolist()
    bodies = model.shape_body.numpy().tolist()
    transforms = model.shape_transform.numpy().tolist()
    scales = model.shape_scale.numpy().tolist()
    flags = model.shape_flags.numpy().tolist()
    colors = model.shape_color.numpy().tolist()
    robot = {index for binding in execution.model_bindings
             for index, label in enumerate(model.body_label) if label.startswith(binding.instance + '/')}
    visible_flag, collide_flag = int(newton.ShapeFlags.VISIBLE), int(newton.ShapeFlags.COLLIDE_SHAPES)
    visible_bodies = {body for index, body in enumerate(bodies) if index not in sites and flags[index] & visible_flag}
    fallback_bodies = robot - visible_bodies
    result = []
    for index, (kind, body, pose, scale) in enumerate(zip(types, bodies, transforms, scales, strict=True)):
        if index in sites:
            continue
        source_visual = bool(flags[index] & visible_flag)
        collision = bool(flags[index] & collide_flag)
        display_fallback = not source_visual and collision and body in fallback_bodies
        visual = source_visual or display_fallback
        if not visual and not collision:
            continue
        result.append((index, newton.GeoType(kind).name, body, pose, scale, colors[index], visual, source_visual,
                       display_fallback, collision, labels[index]))
    return result


def without_hidden_fallbacks(execution, rows):
    """``rows`` of legacy_display_shapes with the colliders MuJoCo's default viewer hides (groups 3-5, alpha 0) no
    longer shown as a display fallback."""
    from ars.world.physics.core.render_export import _hidden_shapes
    hidden, _ = _hidden_shapes(execution.model)
    return [row[:6] + (row[7], row[7], False) + row[9:] if row[0] in hidden and row[8] else row for row in rows]


def as_tuple(shape):
    return (shape.index, shape.type, shape.body, shape.local_pose, shape.scale, shape.color, shape.visual,
            shape.source_visual, shape.display_fallback, shape.collision, shape.label)


class Readbacks:
    """Counts wp.array.numpy() of one model's six static shape arrays (on CPU the call is the readback)."""

    def __init__(self, model):
        import warp as wp
        self.wp, self.count = wp, 0
        self.ids = {id(getattr(model, n)) for n in ('shape_type', 'shape_body', 'shape_transform', 'shape_scale',
                                                    'shape_flags', 'shape_color')}
        self.original = wp.array.numpy

    def __enter__(self):
        outer = self

        def numpy(array, *args, **kwargs):
            if id(array) in outer.ids:
                outer.count += 1
            return outer.original(array, *args, **kwargs)
        self.wp.array.numpy = numpy
        return self

    def __exit__(self, *exc):
        self.wp.array.numpy = self.original


class Contract(unittest.TestCase):
    def test_contract_is_engine_free(self):
        import ast
        from ars.base.contracts.render import scene as render_scene
        tree = ast.parse(Path(render_scene.__file__).read_text(encoding='utf-8'))
        imported = {a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {(n.module or '').split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse(imported & {'numpy', 'warp', 'newton', 'torch'})
        self.assertEqual(render_scene.RENDER_SCENE_SCHEMA, 'ars.render-scene.v1')
        from ars.world.render import scene
        self.assertIs(scene.DISPLAY_TYPES, render_scene.DISPLAY_TYPES)
        self.assertIs(scene.DisplayShape, render_scene.RenderShape)


class CompiledScenes(unittest.TestCase):
    """Real CPU executions: the drop fixture (MuJoCo) with a declared static box, and the Franka and YAM robot
    fixtures (sites; colliders shown as the display of links without visual geometry)."""

    def compile(self, config):
        from ars.base.records.artifacts import RunContext
        from ars.world.scene.compiler import compile_scene
        tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, tmp, True)
        ctx = RunContext.create(task_id='render-scene', candidate_commit='0' * 40, root=tmp / 'runs', cache=tmp / 'cache')
        execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache)
        return execution

    def test_agent_scene_ground(self):
        import json
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.model import build_world
        from ars.agent_workflows_verified.scene_tools.rec import _initial_scene
        from ars.agent_workflows_verified.scene_tools.rendering.geometry import load
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.render.scene import display_shapes

        agent = _initial_scene(0.)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            # New recon scenes keep the implicit ground; a scene that turns it off has none (its own floor or none).
            for scene, expected in (({**agent, 'implicit_ground': False}, False), (agent, True)):
                with self.subTest(ground=expected):
                    execution = self.compile(SceneConfig.from_dict(scene))
                    self.addCleanup(execution.close)
                    execution.step(25)
                    self.assertEqual(execution.state_0.body_q.numpy()[0, 2] < 0., not expected)
                    self.assertEqual('ground' in execution.model.shape_label, expected)
                    self.assertEqual(any(s.type == 'PLANE' for s in display_shapes(execution)), expected)
                    self.assertEqual(build_world(SimpleNamespace(scene=scene, objects=[])).ngeom, int(expected))
                    (Path(folder) / 'scene.json').write_text(json.dumps(scene))
                    self.assertEqual(any(g.object == 'ground' for g in load(folder).geoms), expected)

    def drop_with_static(self):
        from ars.base.contracts.scene.geometry import StaticShape
        from ars.base.project.loading import load_project
        config = load_project(ROOT / 'tests/fixtures/drop.json')[0]
        config = replace(config, solver='mujoco', statics=(StaticShape('table', 'box', (.5, 0., .2), half_extents=(.3, .3, .2)),))
        execution = self.compile(config)
        self.addCleanup(execution.close)
        return execution

    def test_matches_the_legacy_rule(self):
        from ars.base.project.loading import load_project
        from ars.world.render.scene import display_shapes, render_scene
        franka = self.compile(load_project(ROOT / 'tests/fixtures/franka-panda.json')[0])
        self.addCleanup(franka.close)
        yam = self.compile(load_project(ROOT / 'tests/fixtures/yam-linear-4310.json')[0])
        self.addCleanup(yam.close)
        for execution in (self.drop_with_static(), franka, yam):
            scene = render_scene(execution)
            expected = without_hidden_fallbacks(execution, legacy_display_shapes(execution))
            self.assertEqual([as_tuple(s) for s in scene.shapes], expected)
            self.assertEqual([as_tuple(s) for s in display_shapes(execution)], expected)
            self.assertEqual(scene.body_labels, tuple(execution.model.body_label))
            self.assertEqual(scene.device, 'cpu')
            self.assertEqual(scene.world_count, 1)
            meshes = {s.index for s in scene.shapes if s.type == 'MESH'}
            self.assertEqual(set(scene.meshes), meshes)
            for index in meshes:
                self.assertIs(scene.meshes[index], execution.model.shape_source[index])  # shared, not copied
        # the YAM pad bodies hold only group-3 contact boxes: hidden like in MuJoCo, never drawn as a fallback
        pads = [s for s in render_scene(yam).shapes if s.label.endswith(('left_pad/left_pad', 'right_pad/right_pad'))]
        self.assertTrue(pads)
        self.assertFalse(any(s.visual or s.display_fallback for s in pads))
        sites = {i for b in franka.model_bindings for i in b.sites.values()}
        self.assertTrue(sites)
        self.assertFalse(sites & {s.index for s in render_scene(franka).shapes})

    def test_cached_per_generation_and_environment_version(self):
        from ars.world.render.scene import render_scene, scene_key
        execution = self.drop_with_static()
        with Readbacks(execution.model) as reads:
            first = render_scene(execution)
        self.assertEqual(reads.count, 6)  # the six static shape arrays, once
        with Readbacks(execution.model) as reads:
            for _ in range(5):
                self.assertIs(render_scene(execution), first)
        self.assertEqual(reads.count, 0)
        self.assertEqual(first.key, scene_key(execution))
        static = next(s for s in first.shapes if s.label == 'table')
        execution.set_static_position('table', [.1, .2, .2])  # live static edit: environment_version + 1
        moved = render_scene(execution)
        self.assertIsNot(moved, first)
        np.testing.assert_allclose(next(s for s in moved.shapes if s.label == 'table').local_pose[:3], [.1, .2, .2],
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(static.local_pose[:3], [.5, 0., .2], rtol=0, atol=1e-6)  # earlier one unchanged
        self.assertEqual([as_tuple(s) for s in moved.shapes], legacy_display_shapes(execution))
        execution.reset()  # new generation
        reset = render_scene(execution)
        self.assertIsNot(reset, moved)
        self.assertEqual(reset.key, scene_key(execution))
        self.assertEqual([as_tuple(s) for s in reset.shapes], legacy_display_shapes(execution))

    def test_not_weakly_referenceable_stand_in_is_exported_each_time(self):
        from types import SimpleNamespace
        from ars.world.render.scene import render_scene
        execution = self.drop_with_static()
        stand_in = SimpleNamespace(model=execution.model, model_bindings=execution.model_bindings, render_materials={}, render_srgb=(),
                                   read_state=execution.read_state, generation=0, environment_version=0)
        self.assertIsNot(render_scene(stand_in), render_scene(stand_in))
        self.assertEqual([as_tuple(s) for s in render_scene(stand_in).shapes], legacy_display_shapes(execution))


class MeshHelpers(unittest.TestCase):
    def test_helpers_take_mesh_sources(self):
        from types import SimpleNamespace
        from ars.world.render.scene import display_mesh, has_mesh_uvs, mesh_material
        class Mesh:  # weakly referenceable, as newton.Mesh (display_mesh caches per mesh)
            vertices = np.eye(3, dtype=np.float32)
            indices = np.array([0, 1, 2], dtype=np.int32)
            normals = np.tile(np.float32([0, 0, 1]), (3, 1))
            uvs, texture = np.zeros((3, 2)), None
        mesh = Mesh()
        shape = SimpleNamespace(index=4, type='MESH', scale=[1., 1., 1.], material=None)
        for meshes in ({4: mesh}, [None] * 4 + [mesh]):
            self.assertTrue(has_mesh_uvs(meshes, shape))
            self.assertEqual(mesh_material(meshes, shape), {})
            self.assertEqual(display_mesh(meshes, shape)[0].tobytes(), mesh.vertices.tobytes())


class GeometryParity(unittest.TestCase):
    def test_display_types_available_and_match_newton_extent(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        import newton
        from ars.base.contracts.render.scene import DISPLAY_TYPES
        from ars.world.render.registry import RENDERERS
        from ars.world.render.scene import render_scene
        from ars.world.render.nyx.renderer import _shape_mesh
        from ars.world.render.ovrtx.renderer import shape_geometry
        from ars.world.render.newton_warp.tiled import _render_model

        for kind in DISPLAY_TYPES:
            with self.subTest(kind=kind):
                builder = newton.ModelBuilder()
                source = None
                scale = (.31, .47, 0.) if kind in ('CAPSULE', 'CYLINDER', 'CONE') else (.31, .47, .23)
                if kind in ('MESH', 'CONVEX_MESH'):
                    source = newton.Mesh.create_box(.4, .6, .2, compute_inertia=False)
                    expected = source.vertices * np.asarray(scale)
                elif kind == 'HFIELD':
                    source = newton.Heightfield([[0, 1, 2], [4, 3, 1]], 2, 3, hx=.7, hy=.4, min_z=-.2, max_z=.8)
                    expected = newton.Mesh.create_heightfield(
                        (source.min_z + source.data * (source.max_z - source.min_z)).T,
                        2 * source.hx, 2 * source.hy, ground_z=source.min_z, compute_inertia=False).vertices * np.asarray(scale)
                elif kind == 'PLANE':
                    expected = None
                else:
                    args = {'BOX': scale, 'SPHERE': (scale[0],), 'ELLIPSOID': scale,
                            'CAPSULE': scale[:2], 'CYLINDER': scale[:2], 'CONE': scale[:2]}[kind]
                    kwargs = {'up_axis': newton.Axis.Z} if kind in ('CAPSULE', 'CYLINDER', 'CONE') else {}
                    expected = getattr(newton.Mesh, 'create_' + kind.lower())(*args, **kwargs, compute_inertia=False).vertices
                builder.add_shape(body=-1, type=getattr(newton.GeoType, kind), scale=scale, src=source,
                                  cfg=newton.ModelBuilder.ShapeConfig(density=0, is_visible=True, has_shape_collision=False))
                model = builder.finalize(device='cpu')
                execution = SimpleNamespace(model=model, model_bindings=(), render_materials={}, render_srgb=(), read_state=lambda: nullcontext())
                scene = render_scene(execution)
                # Availability's device/dependency prerequisites are independent of geometry.
                available = SimpleNamespace(model=SimpleNamespace(device=SimpleNamespace(is_cuda=True), world_count=1, particle_count=0))
                with patch('ars.world.render.registry.render_scene', return_value=scene), patch(
                        'ars.world.render.registry.importlib.util.find_spec', return_value=object()), patch(
                        'ars.world.render.registry.appearance', return_value=None):
                    self.assertIsNone(RENDERERS['nyx_fast'].availability(available))
                shape = scene.shapes[0]
                if kind not in ('PLANE', 'SPHERE'):
                    bounds = np.stack([expected.min(axis=0), expected.max(axis=0)])
                    for vertices in (_shape_mesh(scene.meshes, shape, None)[0], shape_geometry(scene.meshes, shape, {})[0]):
                        np.testing.assert_allclose([vertices.min(axis=0), vertices.max(axis=0)], bounds, atol=1e-3, rtol=0)
                if kind == 'CONVEX_MESH':
                    # Newton >= 1.8 renders convex hulls itself; the render model keeps the live shape type.
                    self.assertEqual(_render_model(model).shape_type.numpy()[0], int(newton.GeoType.CONVEX_MESH))


class MJCFTextures(unittest.TestCase):
    def test_box_uv_repeat_and_uniform(self):
        from ars.base.contracts.render.mjcf_texture import uvs
        triangle = [(-2., -3., 4.), (2., -3., 4.), (2., 3., 4.)]
        texture = dict(path=None, type=0, texrepeat=(2., 1.), texuniform=False)
        np.testing.assert_allclose(uvs(texture, 'BOX', (2., 3., 4.), [triangle]), [[0., 0.], [2., 0.], [2., 1.]])
        texture['texuniform'] = True
        np.testing.assert_allclose(uvs(texture, 'BOX', (2., 3., 4.), [triangle]), [[0., -2.], [4., -2.], [4., 1.]])

    def test_mjcf_colliders_drawn_like_mujoco(self):
        """A collider MuJoCo's default viewer draws (group 0-2, alpha > 0) is shown on a body that also has a visual
        geom (Newton's import hides it); group 3 and alpha 0 colliders stay hidden, also on a body without visual geoms
        (no display fallback for them), while a group-0 collider alone on its body is its display."""
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            xml = Path(tmp) / 'fixture.xml'
            xml.write_text('<mujoco model="fixture"><worldbody><body name="plate">'
                           '<geom name="detail" type="sphere" size=".01" group="2" contype="0" conaffinity="0"/>'
                           '<geom name="skin" type="box" size=".1 .1 .01" group="0"/>'
                           '<geom name="proxy" type="box" size=".1 .1 .02" group="3"/>'
                           '<geom name="ghost" type="box" size=".1 .1 .03" rgba="1 1 1 0"/>'
                           '<body name="pad" pos="0 0 .2"><geom name="pad_box" type="box" size=".01 .01 .01" group="3"/>'
                           '</body><body name="peg" pos="0 0 .4"><geom name="peg_box" type="box" size=".01 .01 .01"/>'
                           '</body></body></worldbody></mujoco>')
            scene = self.load(xml)
        shown = {s.label.split('/')[-1]: (s.visual, s.display_fallback, s.collision) for s in scene.shapes}
        self.assertEqual(shown['detail'], (True, False, False))
        self.assertEqual(shown['skin'], (True, True, True))
        self.assertEqual(shown['proxy'], (False, False, True))
        self.assertEqual(shown['ghost'], (False, False, True))
        self.assertEqual(shown['pad_box'], (False, False, True))
        self.assertEqual(shown['peg_box'], (True, True, True))

    def test_coincident_collision_mesh_uses_visual_surface(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            xml = Path(tmp) / 'pair.xml'
            (xml.parent / 'part.obj').write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\n'
                                                'f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n')
            xml.write_text('<mujoco model="pair"><asset><mesh name="part" file="part.obj"/>'
                           '<material name="polished" specular=".8"/></asset><worldbody><body name="link">'
                           '<geom name="finish" type="mesh" mesh="part" material="polished" contype="0" conaffinity="0" group="1"/>'
                           '<geom name="contact" type="mesh" mesh="part" rgba=".8 .6 1 .3" group="2"/>'
                           '<geom name="offset" type="mesh" mesh="part" pos=".2 0 0" group="2"/>'
                           '</body></worldbody></mujoco>')
            scene = self.load(xml)
        shapes = {s.label.split('/')[-1]: (s.visual, s.collision) for s in scene.shapes}
        finish = next(s for s in scene.shapes if s.label.endswith('/finish'))
        self.assertAlmostEqual(finish.material['fields']['specular'], .8)
        self.assertEqual(shapes, {'finish': (True, False), 'contact': (False, True), 'offset': (True, True)})

    def test_unnamed_object_geom_rgba_is_srgb(self):
        """A passive object's unnamed opaque box (no material, so no render record) still reads its rgba as sRGB."""
        from ars.base.contracts.render.scene import srgb_to_linear
        from ars.base.contracts.render.scene import linear_color
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            xml = Path(tmp) / 'fixture.xml'
            xml.write_text('<mujoco model="fixture"><worldbody><body name="crate">'
                           '<geom type="box" size=".1 .1 .1" rgba="0.8 0.4 0.2 1"/></body></worldbody></mujoco>')
            scene = self.load(xml, passive=True)
        box, = [s for s in scene.shapes if s.visual]
        self.assertTrue(box.srgb)
        np.testing.assert_allclose(linear_color(box), srgb_to_linear((.8, .4, .2)), rtol=1e-5)

    def load(self, xml, passive=False):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import newton
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.model import PreparedRobot
        from ars.world.robots.adapters.newton import add_model, bind, object_render_srgb
        from ars.world.render.scene import render_scene
        ir = parse(xml, dict(entry=xml.name), dict(home='default'))
        resolved = xml.parent / 'resolved.xml'
        resolved.write_text(ir.native['xml'], encoding='utf8')
        instance = SimpleNamespace(name='sample', position=(0., 0., 0.), quaternion=(0., 0., 0., 1.))
        builder = newton.ModelBuilder()
        pending = add_model(builder, instance, PreparedRobot(ir, xml.parent, resolved), 'mujoco')
        model = builder.finalize(device='cpu')
        execution = SimpleNamespace(model=model, model_bindings=() if passive else bind(model, [pending]), render_materials={},
                                    render_srgb=object_render_srgb(model, [pending]) if passive else (), read_state=lambda: nullcontext())
        return render_scene(execution)

    def test_cabinet_carries_oak_texture(self):
        from PIL import Image
        from ars.base.contracts.render.scene import srgb_to_linear
        from ars.world.render.scene import mesh_material
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            folder = Path(tmp)
            xml = folder / 'cabinet.xml'
            xml.write_bytes((ROOT / 'tests/fixtures/render_cabinet.xml').read_bytes())
            Image.new('RGB', (2, 2), (120, 80, 40)).save(folder / 'oak.png')
            scene = self.load(xml)
            oak = [s for s in scene.shapes if 'base_color_texture' in mesh_material(scene.meshes, s)]
            self.assertEqual(len(oak), 13)
            colors = [[round(c, 4) for c in srgb_to_linear(rgb)] for rgb in ([.62, .43, .25], [.72, .53, .32])]
            for shape in oak:
                mat = mesh_material(scene.meshes, shape)
                self.assertEqual(Path(mat['base_color_texture']['path']), folder / 'oak.png')
                self.assertEqual(Path(shape.material['path']), folder / 'oak.png')
                self.assertEqual(shape.material['texrepeat'], [1., 1.])
                self.assertFalse(shape.material['texuniform'])
                self.assertIn([round(c, 4) for c in mat['base_color']], colors)  # the geom rgba wins

    def test_mjcf_normal_layer_without_rgb(self):
        from PIL import Image
        from ars.base.contracts.render.appearance import effective_material
        from ars.world.render.scene import mesh_material
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            folder = Path(tmp)
            xml = folder / 'part.xml'
            xml.write_text('<mujoco model="part"><asset><texture name="grain" type="2d" file="grain.png"/>'
                           '<material name="surface" metallic=".8" roughness=".32">'
                           '<layer role="normal" texture="grain"/></material></asset>'
                           '<worldbody><body name="part"><geom size=".2" material="surface"/></body></worldbody></mujoco>')
            Image.new('RGB', (2, 2), (128, 128, 255)).save(folder / 'grain.png')
            scene = self.load(xml)
            shape, = scene.shapes
            own = mesh_material(scene.meshes, shape)
            mat = effective_material(None, shape.color, own)
            np.testing.assert_allclose([mat['metallic'], mat['roughness']], [.8, .32])
            self.assertEqual(mat['normal_texture'], dict(path=str(folder / 'grain.png'), projection='mjcf'))
            self.assertEqual(effective_material({'roughness': .2}, shape.color, own)['roughness'], .2)

    def test_obj_material_reaches_render_scene(self):
        from ars.world.render.scene import mesh_material
        from ars.base.contracts.render.appearance import effective_material
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            (root / 'mesh.obj').write_text('mtllib mesh.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
                'vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\nusemtl painted\nf 1/1 3/3 2/2\nf 1/1 2/2 4/4\n'
                'f 1/1 4/4 3/3\nf 2/2 3/3 4/4\n')
            (root / 'mesh.mtl').write_text('newmtl other\nNs 0\nnewmtl painted\nNs 30\nKs .9 .9 .9\n'
                                           'norm normal.png\nmap_Pm metal.png\n')
            Image.new('RGB', (2, 2), (128, 128, 255)).save(root / 'normal.png')
            Image.new('L', (2, 2), 73).save(root / 'metal.png')
            xml = root / 'part.xml'
            xml.write_text('<mujoco model="part"><asset><mesh file="mesh.obj"/></asset><worldbody><body name="part">'
                           '<geom name="shell" type="mesh" mesh="mesh"/></body></worldbody></mujoco>')
            scene = self.load(xml)
            shape, = scene.shapes
            mat = effective_material(None, shape.color, mesh_material(scene.meshes, shape))
            self.assertAlmostEqual(mat['roughness'], .5)
            self.assertEqual(mat['metallic'], 1.)
            self.assertEqual(mat['normal_texture']['path'], str(root / 'normal.png'))
            with Image.open(mat['orm_texture']['path']) as orm:
                self.assertEqual(orm.getpixel((0, 0)), (255, 255, 73))


class MJCFDisplay(unittest.TestCase):
    """What MuJoCo's default viewer shows is what renderers draw: geom groups 3-5 are hidden, MJCF rgba is sRGB."""

    XML = """<mujoco model="box"><worldbody><body name="chassis" pos="0 0 .1"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="shell" type="box" size=".1 .1 .1" rgba=".38 .42 .39 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" size=".1 .1 .1" rgba=".8 .2 .2 1" group="3"/>
      <geom type="capsule" size=".01 .05" rgba="1 1 1 .3" contype="0" conaffinity="0" group="5"/>
      <geom type="sphere" size=".02" pos="0 0 .2" contype="0" conaffinity="0"/>
    </body></worldbody></mujoco>"""

    def execution(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import newton
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.model import PreparedRobot
        from ars.world.robots.adapters.newton import add_model, bind
        folder = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / 'box.xml').write_text(self.XML, encoding='utf8')
        ir = parse(folder / 'box.xml', dict(entry='box.xml'), dict(home='default'))
        resolved = folder / 'resolved.xml'
        resolved.write_text(ir.native['xml'], encoding='utf8')
        instance = SimpleNamespace(name='box', position=(0., 0., 0.), quaternion=(0., 0., 0., 1.))
        builder = newton.ModelBuilder()
        pending = add_model(builder, instance, PreparedRobot(ir, folder, resolved), 'mujoco')
        model = builder.finalize(device='cpu')
        class Execution(SimpleNamespace):  # a weak dict key, as the real one (render_scene and show_geometry key on it)
            __hash__ = object.__hash__
        return Execution(model=model, model_bindings=bind(model, [pending]), render_materials={}, render_srgb=(), read_state=lambda: nullcontext())

    def test_hidden_groups_and_srgb_colours(self):
        from ars.base.contracts.render.scene import linear_color, srgb_to_linear
        from ars.world.render.scene import render_scene
        shown = render_scene(self.execution()).visual_shapes()
        self.assertEqual(sorted(s.type for s in shown), ['BOX', 'SPHERE'])  # group-3 collider and group-5 helper hidden
        shell = next(s for s in shown if s.type == 'BOX')
        self.assertTrue(shell.srgb)
        np.testing.assert_allclose(linear_color(shell), srgb_to_linear((.38, .42, .39)), atol=1e-6)
        self.assertLess(linear_color(shell)[0], .14)
        sphere = next(s for s in shown if s.type == 'SPHERE')  # no rgba in the MJCF: Newton's colour, used as is
        self.assertFalse(sphere.srgb)
        self.assertEqual(linear_color(sphere), tuple(float(c) for c in sphere.color[:3]))

    def test_scene_object_rgba_is_srgb(self):
        """Scene objects and robot packs read MJCF rgba as sRGB through one path (source_material); MTL Kd stays linear."""
        from ars.base.contracts.render.scene import srgb_to_linear
        from ars.base.contracts.render.source_material import render_record
        record = render_record({}, {}, None, [.5, .25, .75, 1.], [.1, .1, .1], None, {})
        np.testing.assert_allclose(record['fields']['base_color'], srgb_to_linear((.5, .25, .75)), atol=1e-6)

    def test_default_stage_when_no_profile(self):
        from unittest import mock
        from ars.base.contracts.render.appearance import APPEARANCE_ENV
        from ars.world.render.registry import DEFAULT_STAGE, appearance
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(APPEARANCE_ENV, None)
            stage = appearance()
        self.assertTrue(DEFAULT_STAGE.is_file())
        self.assertFalse(stage['key_light'])
        self.assertEqual([light['type'] for light in stage['lights']], ['directional', 'directional'])
        self.assertEqual(stage['view']['tone_mapper'], 'Neutral')
        ground = stage['materials'][0]
        self.assertEqual(ground['shapes'], 'ground')
        self.assertTrue(Path(ground['base_color_texture']['path']).is_file())

    def test_geometry_consistency(self):
        from ars.world.render import geometry_check
        from ars.world.render.scene import render_scene
        execution = self.execution()
        scene = render_scene(execution)
        shapes = {s.index: s for s in scene.shapes}
        kinds = sorted((shapes[i].type, shapes[i].collision, role) for i, role in geometry_check.roles(scene).items())
        # the group-3 box collides inside the shown shell (ghost); the sphere above shows with no collider (passes)
        self.assertEqual(kinds, [('BOX', False, 'ghost'), ('BOX', True, 'collider'), ('SPHERE', False, 'passes')])
        report = geometry_check.check(scene, execution.model.body_q.numpy())
        (row,) = report['worst']
        # shown: the 0.2 m shell and the sphere above it (z 0..0.32); collider: the group-3 box (z 0..0.2)
        self.assertAlmostEqual(row['box_iou'], .2 / .32, places=2)
        self.assertEqual((row['invisible_colliders'], row['pass_through_shapes']), (0, 1))
        self.assertEqual((report['schema'], report['bodies'], report['flagged']), ('ars.geometry-consistency.v1', 1, 1))
        self.assertIn('1 shown shape(s) without a collider', report['warnings'][0])
        low = geometry_check.check(scene, execution.model.body_q.numpy(), {row['body']: {0: .3}}, ('front',))
        self.assertEqual(low['worst'][0]['silhouette_iou'], {'front': .3})
        self.assertIn('front silhouette IoU 0.30', low['warnings'][0])


class PhysicsViewPicture(unittest.TestCase):
    """The physics view composes colliders (colour per body, shaded), ghosts and mismatch marks from segment + depth."""

    def test_compose(self):
        from ars.world.render import physics_view as P

        class Pass:
            def __init__(self, segment, depth):
                self.frame = dict(segment=np.asarray(segment, np.int32), depth_z=np.asarray(depth, np.float32))

            def render(self, state, views, outputs):
                return [self.frame]

        segment = np.full((240, 400), -1)
        segment[120:220, 40:200] = 0  # a collider of body A
        shown = np.full((240, 400), -1)
        shown[150:180, 260:340] = 1    # a shown shape with no collider, in the open
        view = P.PhysicsView.__new__(P.PhysicsView)
        view.colour = np.asarray([P.body_colour('robot/a'), P.PASSES, P.BACKGROUND], np.float32)
        view.ghost = np.asarray([0, 2, 0], np.int8)
        view.renderers = [Pass(segment, np.where(segment >= 0, 2., 0.)), Pass(shown, np.where(shown >= 0, 1.5, 0.))]
        image = view.render(None, dict(fx=300., fy=300., cx=120., cy=170.))  # the optical axis hits (170, 120)
        self.assertEqual(image.shape, (240, 400, 3))
        self.assertEqual(tuple(image[239, 399]), P.BACKGROUND)
        np.testing.assert_allclose(image[170, 120], P.body_colour('robot/a'), atol=2)  # facing the camera: full light
        mark = np.asarray(P.PASSES) * P.PASSES_ALPHA + np.asarray(P.BACKGROUND) * (1 - P.PASSES_ALPHA)
        np.testing.assert_allclose(image[165, 300], mark, atol=2)
        self.assertEqual(P.body_colour('robot/a'), P.body_colour('robot/a'))
        self.assertNotEqual(P.body_colour('robot/a'), P.body_colour('robot/b'))


class StageFloor(unittest.TestCase):
    """VIS-09/10 content measures leave the default stage floor out: an empty floor is flat, objects stay foreground."""

    def checker(self):
        y, x = np.mgrid[:240, :320]
        board = np.where(((x // 40) + (y // 40)) % 2, 110, 88).astype(np.uint8)
        return np.repeat(board[..., None], 3, axis=2)

    def test_empty_floor_is_flat(self):
        from ars.base.contracts.render import image_content
        image = self.checker()
        self.assertIsNone(image_content.problem(image_content.stats(image)))  # the texture alone reads as content
        flat = image_content.stats(image, np.ones(image.shape[:2], dtype=bool))
        self.assertIn('flat or uniform', image_content.problem(flat))
        self.assertEqual(flat['foreground'], 0.)
        self.assertAlmostEqual(flat['p99'], image_content.stats(np.full_like(image, 99))['p99'], places=3)

    def test_objects_on_the_floor_stay_foreground(self):
        from ars.base.contracts.render import image_content
        image = self.checker()
        image[60:180, 100:220] = 230
        mask = np.ones(image.shape[:2], dtype=bool)
        mask[60:180, 100:220] = False
        row = image_content.stats(image, mask)
        self.assertIsNone(image_content.problem(row))
        self.assertAlmostEqual(row['foreground'], 120 * 120 / (240 * 320), places=2)
        step = image_content.STRIDE
        self.assertEqual(image_content.stats(image, mask[::step, ::step]), row)  # a mask rendered at the stride

    def test_stage_shapes(self):
        from types import SimpleNamespace
        from ars.base.contracts.render.appearance import compose_appearance, load_appearance
        from ars.world.render.registry import DEFAULT_STAGE, stage_shapes
        shapes = [SimpleNamespace(index=i, label=label) for i, label in enumerate(['ground', 'mug', 'robot/link1'])]
        scene = SimpleNamespace(visual_shapes=lambda: shapes)
        stage = load_appearance(DEFAULT_STAGE)
        self.assertEqual(stage_shapes(scene, compose_appearance(stage)), frozenset({0}))
        # A profile rule that matches the floor first styles it instead of the stage.
        profile = dict(stage, materials=[{'shapes': '*', 'base_color': (.5, .5, .5)}])
        self.assertEqual(stage_shapes(scene, compose_appearance(stage, profile=profile)), frozenset())


    def test_raw_body_shape_labels(self):
        from types import SimpleNamespace
        from ars.world.physics.core.builders.rigid import build_bodies
        import newton
        builder = newton.ModelBuilder()
        bodies = [
            SimpleNamespace(name='walnut_block', half_extents=(0.02, 0.02, 0.02), position=(0.0, 0.0, 0.1),
                            quaternion=(0.0, 0.0, 0.0, 1.0), density=700.0, friction=0.5, kinematic=False, role=None),
            SimpleNamespace(name='brass_puck', half_extents=(0.03, 0.03, 0.01), position=(0.2, 0.0, 0.1),
                            quaternion=(0.0, 0.0, 0.0, 1.0), density=8500.0, friction=0.14, kinematic=False, role=None),
        ]
        entities = build_bodies(builder, bodies, gap=0.0)
        self.assertEqual(builder.shape_label[entities['walnut_block'][0]], 'walnut_block')
        self.assertEqual(builder.shape_label[entities['brass_puck'][0]], 'brass_puck')


if __name__ == '__main__':
    unittest.main()
