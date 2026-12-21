"""Render system: Blender camera maths, light conversion, render.json validation, and render.py on the test cabinet."""
import contextlib
import io
import json
import math
import os
import unittest
from pathlib import Path

import numpy as np

import r2s_cabinet as cabinet
from r2s_support import DOOR_TEXTURE, run_rec, texture_png
from test_r2s_checks import POSITION, build, look_at, pick, run_modules
from ars.agent_workflows_verified.scene_tools.lib import project, srgb_to_linear
from ars.agent_workflows_verified.scene_tools.rendering import camera as cam_mod
from ars.agent_workflows_verified.scene_tools.rendering import lights as light_mod
from ars.agent_workflows_verified.scene_tools.rendering import spec as spec_mod


def run_render(*argv):
    from ars.agent_workflows_verified.scene_tools import render
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            render.main(list(argv))
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue(), err.getvalue()


class JointKinds(unittest.TestCase):
    def test_numpy_joint_types_compare_as_int(self):
        # MjModel.jnt_type holds numpy int32; on Linux mujoco builds "np.int32 in (mjtJoint...)" and a dict keyed
        # by mjtJoint members find nothing although == holds, which dropped every joint from the render state.
        import mujoco
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint type="hinge"/><geom size=".1"/></body>'
            '<body pos="1 0 0"><joint type="slide"/><geom size=".1"/></body>'
            '<body pos="2 0 0"><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
        self.assertEqual([geometry.joint_kind(m.jnt_type[j]) for j in range(m.njnt)], ["hinge", "slide", None])
        self.assertEqual(geometry.joint_kind(np.int32(int(mujoco.mjtJoint.mjJNT_SLIDE))), "slide")
        self.assertEqual(geometry.joint_kind(mujoco.mjtJoint.mjJNT_HINGE), "hinge")
        self.assertIsNone(geometry.joint_kind(np.int32(int(mujoco.mjtJoint.mjJNT_BALL))))


class Camera(unittest.TestCase):
    def test_euler_round_trip(self):
        for deg in ([10, 20, 30], [-75, 5, 170], [90, 0, -45], [0, 0, 0]):
            R = cam_mod.euler_xyz_matrix(deg)
            np.testing.assert_allclose(cam_mod.euler_xyz_matrix(cam_mod.matrix_to_euler_xyz(R)), R, atol=1e-12)

    def test_default_camera_looks_down(self):
        c2w = cam_mod.camera_to_world_cv({"location": [0, 0, 5], "rotation_euler_deg": [0, 0, 0]})
        np.testing.assert_allclose(c2w[:3, 2], [0, 0, -1])  # OpenCV forward
        np.testing.assert_allclose(c2w[:3, 1], [0, -1, 0])  # image down = world -Y, so image up = +Y

    def test_frame_round_trip_is_exact(self):
        """Off-centre principal point and fx != fy (both ways) survive frame -> Blender fields -> K, c2w."""
        c2w = look_at((2.0, -1.0, 1.5), (0.3, 0.4, 0.5))
        for K, W, H in (([[1500.0, 0, 951.3], [0, 1497.0, 730.8], [0, 0, 1]], 1920, 1440),
                        ([[400.0, 0, 300.0], [0, 410.0, 200.0], [0, 0, 1]], 640, 480),
                        ([[250.0, 0, 160.0], [0, 250.0, 120.0], [0, 0, 1]], 320, 240)):
            fields = {**cam_mod.DEFAULTS, **cam_mod.from_frame(K, c2w, W, H)}
            np.testing.assert_allclose(cam_mod.intrinsics(fields, W, H), K, atol=1e-9)
            np.testing.assert_allclose(cam_mod.camera_to_world_cv(fields), c2w, atol=1e-9)
            self.assertEqual(cam_mod.resolution(fields), (W, H))

    def test_percentage_matches_resampled_K(self):
        K = np.array([[1500.0, 0, 951.3], [0, 1497.0, 730.8], [0, 0, 1]])
        fields = {**cam_mod.DEFAULTS, **cam_mod.from_frame(K, np.eye(4), 1920, 1440)}
        W, H = cam_mod.resolution(fields, 50)
        np.testing.assert_allclose(cam_mod.intrinsics(fields, W, H), cam_mod.scale_K(K, 1920, 1440, W, H), atol=1e-9)

    def test_sensor_fit_and_shift(self):
        cam = {**cam_mod.DEFAULTS, "lens": 36.0, "sensor_width": 36.0}
        K = cam_mod.intrinsics(cam, 800, 600)  # AUTO: sensor width maps to the longer side
        self.assertAlmostEqual(K[0, 0], 800.0)
        K = cam_mod.intrinsics({**cam, "resolution_x": 600, "resolution_y": 800}, 600, 800)
        self.assertAlmostEqual(K[1, 1], 800.0)
        K = cam_mod.intrinsics({**cam, "sensor_fit": "VERTICAL", "sensor_height": 24.0, "lens": 24.0}, 800, 600)
        self.assertAlmostEqual(K[1, 1], 600.0)
        K = cam_mod.intrinsics({**cam, "shift_x": 0.1, "shift_y": 0.1}, 800, 600)
        self.assertAlmostEqual(K[0, 2], 399.5 - 80.0)  # shift is a fraction of the longer side
        self.assertAlmostEqual(K[1, 2], 299.5 + 80.0)

    def test_look_at_centres_target(self):
        cam = {**cam_mod.DEFAULTS, "name": "c", "location": [1.0, -2.0, 1.2], "look_at": [0.2, 0.3, 0.4]}
        v = cam_mod.view(cam)
        uv, z = project(v["K"], v["c2w"], [[0.2, 0.3, 0.4]])
        np.testing.assert_allclose(uv[0], [(v["width"] - 1) / 2, (v["height"] - 1) / 2], atol=1e-9)
        self.assertGreater(z[0], 0)


class Lights(unittest.TestCase):
    def test_inspection_lighting(self):
        sun = light_mod.nyx_sun()
        self.assertAlmostEqual(sun["intensity"], 2.0 * 683)
        self.assertAlmostEqual(-sun["direction"][2], math.cos(math.radians(35)), places=9)  # 35 degrees off vertical
        self.assertEqual(light_mod.nyx_sky(), [0.3 * 683] * 3)
        s = light_mod.nyx_sensor()
        gain = s["shutterSpeed"] * s["iso"] / (120 * s["aperture"] ** 2) * light_mod.NYX_GAIN_CAL
        self.assertAlmostEqual(gain, 1.0 / 683)

    def test_obj_has_face_normals(self):
        """Nyx smooths shared-vertex normals unless the OBJ carries them; every face gets its own flat normal."""
        import tempfile
        from ars.agent_workflows_verified.scene_tools.rendering import bundle
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        f = np.array([[0, 2, 1], [0, 1, 3]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.obj"
            bundle.write_obj(path, v, f)
            lines = path.read_text().splitlines()
        vn = [list(map(float, l.split()[1:])) for l in lines if l.startswith("vn ")]
        np.testing.assert_allclose(vn, [[0, 0, -1], [0, -1, 0]])
        self.assertEqual([l for l in lines if l.startswith("f ")], ["f 1//1 3//1 2//1", "f 1//2 2//2 4//2"])

    def test_black_output_halves_samples(self):
        """All-black Nyx output is rerun with half the samples, down to NYX_MIN_SAMPLES."""
        import sys
        import tempfile
        from unittest import mock
        from ars.agent_workflows_verified.scene_tools import render
        # stand-in worker: black above black_above samples, like a GPU batch that overruns the watchdog
        worker = ("import json, sys\nfrom pathlib import Path\njob = Path(sys.argv[1])\nspec = json.loads(job.read_text())\n"
                  "black = spec['samples'] > spec['black_above']\n"
                  "(job.parent / 'result.json').write_text(json.dumps({'samples': spec['samples'], "
                  "'cameras': [{'name': 'c', 'black': black}]}))\n")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "nyx_engine.py").write_text(worker)
            job = Path(tmp) / "job.json"
            with mock.patch.object(render, "RENDERING_DIR", Path(tmp)):
                for black_above, want in ((32, (32, False)), (0, (render.NYX_MIN_SAMPLES, True))):
                    job.write_text(json.dumps({"samples": 128, "black_above": black_above, "meshes": []}))
                    info = render._run_nyx({"render_python": sys.executable}, job)
                    self.assertEqual((info["samples"], info["cameras"][0]["black"]), want)
                    self.assertEqual(info["requested_samples"], 128)


class Spec(unittest.TestCase):
    def test_defaults_and_errors(self):
        out = spec_mod.normalize({"schema": spec_mod.SCHEMA})
        self.assertEqual(out["render"]["engine"], "WORKBENCH")
        self.assertEqual(out["cameras"], [])
        bad = [
            ({"schema": "x"}, "schema"),
            ({"schema": spec_mod.SCHEMA, "cameras": [{"name": "c", "location": [0, 0, 1], "power": 3}]}, "unknown fields"),
            ({"schema": spec_mod.SCHEMA, "cameras": [{"name": "c", "location": [0, 0, 1], "look_at": [0, 0, 0],
                                                     "rotation_euler_deg": [0, 0, 0]}]}, "not both"),
            ({"schema": spec_mod.SCHEMA, "cameras": [{"name": "c", "location": [0, 0, 1]},
                                                    {"name": "c", "location": [0, 0, 2]}]}, "duplicate"),
            ({"schema": spec_mod.SCHEMA, "cameras": [{"name": "c", "frame": 5}]}, "unknown frame"),
            ({"schema": spec_mod.SCHEMA, "render": {"engine": "CYCLES"}}, "engine"),
        ] + [({"schema": spec_mod.SCHEMA, key: {}}, f"render.json: {key} no longer exist: set the scene's lighting "
              "with ars_scene_set_lighting") for key in ("lights", "world", "view", "materials")]
        for raw, message in bad:
            with self.assertRaises(spec_mod.SpecError) as ctx:
                spec_mod.normalize(raw, {})
            self.assertIn(message, str(ctx.exception))

    def test_frame_expansion_and_override(self):
        from ars.agent_workflows_verified.scene_tools.lib import Frame
        K = np.array([[250.0, 0, 150.0], [0, 250.0, 125.0], [0, 0, 1]])
        frames = {7: Frame(7, "f.png", 320, 240, K, look_at((2, 0, 1), (0, 0, 0)))}
        cam = spec_mod.normalize_camera({"frame": 7}, frames)
        self.assertEqual(cam["name"], "frame_7")
        np.testing.assert_allclose(cam_mod.intrinsics(cam, 320, 240), K, atol=1e-9)
        moved = spec_mod.normalize_camera({"name": "m", "frame": 7, "location": [3, 0, 1], "look_at": [0, 0, 0]}, frames)
        self.assertNotIn("rotation_euler_deg", moved)
        self.assertEqual(moved["lens"], cam["lens"])


MATERIAL_XML = """<mujoco><asset>
  <texture name="chk" type="2d" builtin="checker" width="8" height="8" rgb1="1 1 1" rgb2="0 0 0"/>
  <material name="glass" rgba="0.6 0.8 0.9 0.3" roughness="0.1"/>
  <material name="lamp" rgba="1 0.9 0.8 1" emission="2" metallic="0.5"/>
  <material name="plain" rgba="0.2 0.3 0.4 1"/>
  <material name="tiled" texture="chk"/>
</asset><worldbody>
  <geom name="glass" size="1" material="glass"/><geom name="lamp" size="1" material="lamp"/>
  <geom name="plain" size="1" material="plain"/><geom name="tiled" size="1" material="tiled"/>
  <geom name="bare" size="1" rgba="0.5 0.5 0.5 0.5"/>
</worldbody></mujoco>"""


class Materials(unittest.TestCase):
    def test_mjcf_fields_reach_the_render_material(self):
        import tempfile
        from unittest.mock import patch
        from types import SimpleNamespace
        from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod, geometry
        with tempfile.TemporaryDirectory() as d:
            entry = Path(d) / "object.xml"
            from PIL import Image
            Image.new("RGB", (2, 2), (128, 128, 255)).save(Path(d) / "normal.png")
            xml = MATERIAL_XML.replace('<material name="glass"', '<texture name="n" type="2d" file="normal.png"/>'
                                       '<material name="glass"').replace('roughness="0.1"/>',
                                       'roughness="0.1"><layer role="normal" texture="n"/></material>')
            entry.write_text(xml.replace("<worldbody>", '<worldbody><body name="b">')
                             .replace("</worldbody>", "</body></worldbody>"))
            obj = dict(name="X", entry=entry, position=[0, 0, 0], quaternion=[0, 0, 0, 1],
                       home=None, initial_joints={})
            with patch.object(geometry, "_objects", return_value=({}, [obj])):
                geoms = geometry.load(d, ground=False).geoms
        mats = {g.label: mat for g, mat in zip(geoms, bundle_mod.materials(SimpleNamespace(geoms=geoms)))}
        self.assertEqual(mats["X/glass"]["normal_texture"]["file"], str(Path(d) / "normal.png"))
        glass = next(g for g in geoms if g.label == "X/glass")
        self.assertEqual(bundle_mod.uv_mod.corner_uvs(glass, mats["X/glass"]["normal_texture"]).shape, (len(glass.faces), 3, 2))
        self.assertAlmostEqual(mats["X/glass"]["alpha"], 0.3, places=6)
        self.assertAlmostEqual(mats["X/glass"]["roughness"], 0.1, places=6)
        self.assertEqual(mats["X/glass"]["metallic"], 0.0)
        self.assertAlmostEqual(mats["X/bare"]["alpha"], 0.5, places=6)
        # MJCF emission glows in the object's MJCF colour (sRGB rgba, decoded to linear).
        np.testing.assert_allclose(mats["X/lamp"]["emission_color"], srgb_to_linear([1., .9, .8]), atol=1e-6)
        self.assertEqual(mats["X/lamp"]["emission_strength"], 2.)
        self.assertAlmostEqual(mats["X/lamp"]["metallic"], 0.5, places=6)
        self.assertEqual((mats["X/plain"]["roughness"], mats["X/plain"]["emission_strength"]), (bundle_mod.DEFAULT_ROUGHNESS, 0.0))
        self.assertEqual(mats["X/tiled"]["roughness"], bundle_mod.DEFAULT_ROUGHNESS)
        from ars.agent_workflows_verified.scene_tools import render
        notes = render._material_notes(SimpleNamespace(geoms=geoms), list(mats.values()))
        self.assertEqual(notes, ["MJCF textures shown as their mean colour times rgba (as in ARS): 1 geom(s): X/tiled (builtin texture)",
                                 "alpha < 1 is rendered opaque by NYX (export-blender keeps it): 2 geom(s): X/glass, X/bare"])


def look_file(scene, obj, materials, assign):
    path = scene / "evidence" / "look" / f"{obj}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": "scene-recon.look.v2", "object": obj, "materials": materials, "assign": assign}))
    return path


FRONT = {"name": "front", "location": [3.0, 0.5, 0.27], "look_at": [1.0, 0.5, 0.27], "lens": 50,
         "resolution_x": 320, "resolution_y": 240}  # level with the door centre (z 0.271): image rows above it are higher


def textured_door(scene, projection="planar_yz", render=None):
    """K01 door front textured (upper half red), its top tiled with the same image; render.json with FRONT."""
    texture_png(scene / "evidence" / "look" / "tex" / "two.png")
    look_file(scene, "K01", {
        "paint": {"base_color_texture": {**DOOR_TEXTURE, "projection": projection}, "source": "test"},
        "tiles": {"base_color_texture": {"path": "evidence/look/tex/two.png", "projection": "planar_xy", "size": [0.1, 0.1]},
                  "base_color": [0.5, 0.5, 0.5], "source": "test"}},
        [{"geoms": "door_panel", "material": "paint"}, {"geoms": "top", "material": "tiles"}])
    spec = {"schema": spec_mod.SCHEMA, "render": {"resolution_percentage": 100, **(render or {})}, "cameras": [FRONT]}
    (scene / "evidence" / "render.json").write_text(json.dumps(spec))


def door_halves(scene, image_u8):
    """Mean sRGB colour of the door front's pixels above and below its centre row (FRONT camera, 100 %)."""
    from ars.agent_workflows_verified.scene_tools.rendering import geometry, raycast
    g = geometry.load(scene)
    caster = raycast.Caster(np.concatenate([x.vertices for x in g.geoms]),
                            np.concatenate([x.faces + sum(len(y.vertices) for y in g.geoms[:i]) for i, x in enumerate(g.geoms)]),
                            np.concatenate([np.full(len(x.faces), i) for i, x in enumerate(g.geoms)]))
    view = cam_mod.view(spec_mod.load(scene)["cameras"][0], 100, g.targets())
    _, ids, normals, _ = raycast.cast_view(caster, view)
    door = (ids == [x.label for x in g.geoms].index("K01/door_panel")) & (normals[..., 0] > 0.99)
    rows = np.arange(ids.shape[0])[:, None]
    centre = np.median(np.nonzero(door)[0])
    img = np.asarray(image_u8, dtype=float)[..., :3]
    upper, lower = door & (rows < centre - 8), door & (rows > centre + 8)
    return img[upper].mean(0), img[lower].mean(0), int(upper.sum()), int(lower.sum())


class Textures(unittest.TestCase):
    """recon.rendering.uv: metric corner UVs (box never mirrored), mesh texture coordinates as written, sampling."""

    def test_box_projection_axes_offset_and_handedness(self):
        import trimesh
        from types import SimpleNamespace
        from ars.agent_workflows_verified.scene_tools.rendering import uv
        h = 0.5
        tris = {(0, 1): [[h, -h, -h], [h, h, -h], [h, h, h]], (0, -1): [[-h, -h, -h], [-h, h, h], [-h, h, -h]],
                (1, 1): [[h, h, -h], [-h, h, -h], [-h, h, h]], (1, -1): [[-h, -h, -h], [h, -h, -h], [h, -h, h]],
                (2, 1): [[-h, -h, h], [h, -h, h], [h, h, h]], (2, -1): [[-h, -h, -h], [h, h, -h], [h, -h, -h]]}
        expect = {(0, 1): lambda p: (p[1], p[2]), (0, -1): lambda p: (-p[1], p[2]), (1, 1): lambda p: (-p[0], p[2]),
                  (1, -1): lambda p: (p[0], p[2]), (2, 1): lambda p: (p[0], p[1]), (2, -1): lambda p: (-p[0], p[1])}
        tex = {"projection": "box", "tile_m": [2.0, 4.0], "offset": [0.25, 0.5]}
        for key, corners in tris.items():
            v = np.array(corners, float)
            g = SimpleNamespace(local=v, vertices=v + 7.0, faces=np.array([[0, 1, 2]]), texcoord=None)
            want = [[a / 2.0 + 0.25, b / 4.0 + 0.5] for a, b in map(expect[key], v)]
            np.testing.assert_allclose(uv.corner_uvs(g, tex)[0], want, atol=1e-12, err_msg=str(key))
        # seen from outside, no textured triangle is mirrored (counter-clockwise faces keep counter-clockwise UVs)
        for mesh in (trimesh.creation.box(extents=[0.4, 0.6, 0.8]), trimesh.creation.icosphere(subdivisions=2, radius=0.3),
                     trimesh.creation.cylinder(radius=0.2, height=0.5, sections=24)):
            g = SimpleNamespace(local=np.asarray(mesh.vertices), vertices=None, faces=np.asarray(mesh.faces), texcoord=None)
            c = uv.corner_uvs(g, {"projection": "box", "tile_m": [1.0, 1.0], "offset": [0.0, 0.0]})
            e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
            area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            self.assertTrue((area > -1e-12).all(), area.min())
        v = np.array(tris[(1, -1)], float)
        g = SimpleNamespace(local=v, vertices=v, faces=np.array([[0, 1, 2]]), texcoord=None)
        np.testing.assert_allclose(uv.corner_uvs(g, {"projection": "planar_xz", "tile_m": [1.0, 1.0], "offset": [0.0, 0.0]})[0],
                                   v[:, [0, 2]])
        self.assertIsNone(uv.corner_uvs(g, {"projection": "mesh", "tile_m": [1.0, 1.0], "offset": [0.0, 0.0]}))
        g.texcoord = np.array([[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
        np.testing.assert_allclose(uv.corner_uvs(g, {"projection": "mesh", "tile_m": [1.0, 1.0], "offset": [0.5, 0.0]}),
                                   g.texcoord + [0.5, 0.0])

    def test_sampling_is_v_up_and_repeats(self):
        import tempfile
        from ars.agent_workflows_verified.scene_tools.rendering import uv
        with tempfile.TemporaryDirectory() as d:
            path = texture_png(Path(d) / "two.png", size=8)
            red, green = uv.sample(path, np.array([[0.3, 0.8], [0.3, 0.2]]))
            self.assertGreater(red[0], 10 * red[1])  # v = 0.8 is the upper half of the image
            self.assertGreater(green[1], 10 * green[0])
            np.testing.assert_allclose(uv.sample(path, np.array([[2.3, -1.2]])), uv.sample(path, np.array([[0.3, 0.8]])), atol=1e-6)
            mean = uv.mean_linear(path)
            lin = lambda c: ((c / 255 + .055) / 1.055) ** 2.4
            np.testing.assert_allclose(mean, [(lin(200) + lin(30)) / 2] * 2 + [lin(30)], rtol=1e-5)
            uv._IMAGES.clear()

    def test_mesh_coordinates_as_written(self):
        """MuJoCo moves a mesh to its inertia frame and flips OBJ v; geometry undoes both, per triangle corner."""
        import tempfile
        import mujoco
        from ars.agent_workflows_verified.checks.model import geom_local_mesh
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tets = {"a": np.array([[1.0, 2.0, 3.0], [1.4, 2.0, 3.0], [1.0, 2.5, 3.0], [1.0, 2.0, 3.3]]),
                    "b": np.array([[-0.5, 0.1, 0.2], [0.3, 0.1, 0.2], [-0.5, 0.2, 0.2], [-0.5, 0.1, 0.9]])}
            for name, v in tets.items():
                vt = v[:, :2] * [0.5, 0.25] + [0.1, 0.05]  # one distinct coordinate per vertex
                lines = [f"v {x} {y} {z}" for x, y, z in v] + [f"vt {a} {b}" for a, b in vt]
                lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in ((1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4))]
                (d / f"{name}.obj").write_text("\n".join(lines) + "\n")
            (d / "m.xml").write_text('<mujoco><asset><mesh name="a" file="a.obj"/><mesh name="b" file="b.obj"/></asset>'
                                     '<worldbody><geom type="mesh" mesh="a"/><geom type="mesh" mesh="b" pos="0.3 0 0"/>'
                                     '</worldbody></mujoco>')
            m = mujoco.MjModel.from_xml_path(str(d / "m.xml"))
            for g, name in enumerate(tets):
                local, faces = geom_local_mesh(m, g)
                self.assertGreater(np.abs(local.mean(0) - tets[name].mean(0)).max(), 0.05)  # MuJoCo did move it
                written, uvs = geometry._as_written(m, g, local)
                corners = written[faces]
                which = np.argmin(np.linalg.norm(corners[:, :, None] - tets[name][None, None], axis=-1), axis=-1)
                np.testing.assert_allclose(corners, tets[name][which], atol=1e-6)
                np.testing.assert_allclose(uvs, (tets[name][:, :2] * [0.5, 0.25] + [0.1, 0.05])[which], atol=1e-6)


class Looks(unittest.TestCase):
    """evidence/look/<object>.json: validation, merge order MJCF -> look -> render.json, ARS profile, checks."""

    def setUp(self):
        self.box, self.scene = build("good")
        self.addCleanup(self.box.cleanup)

    def test_validation(self):
        from ars.agent_workflows_verified.scene_tools.rendering import looks
        ok = {"schema": looks.SCHEMA, "object": "K01", "materials": {"m": {"roughness": 0.5, "source": "prior"}},
              "assign": [{"geoms": "*", "material": "m"}]}
        self.assertEqual(looks.normalize(ok, "K01")["materials"], {"m": {"roughness": 0.5}})
        bad = [({"object": "K02"}, "object must equal the file name stem 'K01'"),
               ({"colour": 1}, "unknown fields ['colour']"),
               ({"materials": {"m": {"roughness": 0.5}}}, "materials.m.source: say where the values come from"),
               ({"materials": {"m": {"roughness": 1.5, "source": "x"}}}, "materials.m.roughness: expected a value in [0,1]"),
               ({"materials": {"m": {"source": "x"}}}, "materials.m: give at least one material field"),
               ({"materials": {"m": {"alpha": 1, "source": "x"}, "n": {"alpha": 1, "source": "x"}}},
                "materials not assigned to any geoms: ['n']"),
               ({"assign": [{"geoms": "*", "material": "z"}]}, "assign[0].material: unknown material 'z'")]
        for change, message in bad:
            with self.assertRaises(looks.LookError) as caught:
                looks.normalize({**ok, **change}, "K01")
            self.assertIn(message, str(caught.exception))
            self.assertTrue(str(caught.exception).startswith("evidence/look/K01.json"), caught.exception)
        look_file(self.scene, "K02", ok["materials"], ok["assign"])
        code, _, err = run_render("shot", "--frame", "10", "--scene", str(self.scene))
        self.assertEqual(code, 2)
        self.assertIn("evidence/look/K02.json: scene.json has no object 'K02'", err)

    def test_merge_order_problems_and_ars_profile(self):
        import argparse
        from ars.agent_workflows_verified.scene_tools import render
        from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod, looks
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        look_file(self.scene, "K01", {
            "red": {"base_color": [0.8, 0.1, 0.1], "roughness": 0.2, "source": "test"},
            "wood": {"roughness": 0.4, "alpha": 0.5, "source": "test"},
            "glow": {"emission_strength": 3.0, "source": "test"}}, [
            {"geoms": "door_grip", "material": "red"}, {"geoms": "drawer_front", "material": "glow"},
            {"geoms": "nope_*", "material": "red"}, {"geoms": "door_grip", "material": "wood"}, {"geoms": "*", "material": "wood"}])
        ws = Workspace(self.scene)
        _, _, geometry = render._load(argparse.Namespace(), ws)
        mats = {g.label: m for g, m in zip(geometry.geoms, bundle_mod.materials(geometry))}
        grey = [0.5, 0.5, 0.5]  # MuJoCo's default geom rgba
        self.assertEqual((mats["K01/door_grip"]["base_color"], mats["K01/door_grip"]["roughness"]), ([0.8, 0.1, 0.1], 0.2))
        np.testing.assert_allclose(mats["K01/door_post_a"]["base_color"], grey, atol=1e-6)
        self.assertEqual((mats["K01/door_post_a"]["roughness"], mats["K01/door_post_a"]["alpha"]), (0.4, 0.5))
        np.testing.assert_allclose(mats["K01/drawer_front"]["emission_color"], grey, atol=1e-6)  # glows in its colour
        self.assertEqual(mats["K01/drawer_front"]["emission_strength"], 3.0)
        self.assertEqual(mats["ground"]["roughness"], bundle_mod.DEFAULT_ROUGHNESS)
        self.assertEqual(geometry.look_problems, [
            "evidence/look/K01.json: assign[2] 'nope_*' matches no geom of K01 (geoms: bottom, top, side_l, side_r, back, "
            "divider, door_panel, door_grip ...)",
            "evidence/look/K01.json: assign[3] 'door_grip' is shadowed: earlier assignments already take all its geoms"])
        code, out, err = run_render("shot", "--frame", "10", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertIn("note: evidence/look/K01.json: assign[2] 'nope_*' matches no geom of K01", out)

        path, profile, expected, notes = render.ars_appearance(ws)
        self.assertEqual(path, ws.output_root / "looks" / "ars_appearance.json")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), profile)
        rules = profile["materials"]
        self.assertEqual([r["shapes"] for r in rules], [
            "ground", "K01/k01/worldbody/carcass/door/door[-_]grip", "K01/k01/worldbody/carcass/drawer/drawer[-_]front", "K01/*"])
        self.assertEqual(profile["schema"], "ars.render-appearance.v2")
        self.assertEqual(rules[0]["base_color"], [0.5, 0.5, 0.5])  # ground: our stand-in colour, ARS's is unknown
        self.assertEqual(rules[1], {"shapes": rules[1]["shapes"], "roughness": 0.2, "metallic": 0.0, "double_sided": True,
                                    "base_color": [0.8, 0.1, 0.1]})
        self.assertEqual(rules[-1]["base_color"], grey)  # no rgba written: ARS would pick a palette colour
        self.assertEqual((rules[-1]["roughness"], rules[-1]["double_sided"]), (0.4, True))
        np.testing.assert_allclose(rules[2]["emission_color"], grey, rtol=1e-6)
        self.assertEqual(rules[2]["emission_strength"], 3.0)
        self.assertEqual(len(expected), 16)  # 15 geoms + ground
        self.assertEqual(expected["K01/k01/worldbody/carcass/door/door_grip"],
                         {"base_color": [0.8, 0.1, 0.1], "roughness": 0.2, "metallic": 0.0, "emission": [0.0, 0.0, 0.0],
                          "double_sided": True, "alpha_mode": "opaque", "textures": {}})
        np.testing.assert_allclose(expected["K01/k01/worldbody/carcass/drawer/drawer_front"]["emission"],
                                   np.array(grey) * 3.0 * light_mod.LM_PER_W, rtol=1e-6)
        self.assertIn("alpha < 1 without alpha_mode 'mask' is shown opaque by ARS (Nyx): 13 geom(s)", notes[2])
        code, out, err = run_render("ars-appearance", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertIn("(4 rules for 16 shapes; look files: K01)", out)

    def test_texture_validation(self):
        from ars.agent_workflows_verified.scene_tools.rendering import looks
        tex = texture_png(self.scene / "evidence" / "look" / "tex" / "two.png")
        (self.scene / "evidence" / "look" / "tex" / "fake.png").write_text("not an image")
        (self.scene / "evidence" / "note.txt").write_text("x")
        planar = {"path": "evidence/look/tex/two.png", "projection": "planar_xy", "size": [0.5, 0.5]}
        ok = {"schema": looks.SCHEMA, "object": "K01", "assign": [{"geoms": "*", "material": "m"}],
              "materials": {"m": {"base_color_texture": planar, "source": "test"}}}
        t = looks.normalize(ok, "K01", scene_root=self.scene)["materials"]["m"]["base_color_texture"]
        self.assertEqual((t["path"], t["tile_m"], t["projection"], t["offset"]),
                         ("evidence/look/tex/two.png", [0.5, 0.5], "planar_xy", [0.5, 0.5]))
        self.assertEqual(Path(t["file"]), tex.resolve())
        bad = [({**planar, "path": str(tex)}, "must be relative to the scene root"),
               ({**planar, "path": "../outside.png"}, "leaves the scene root"),
               ({**planar, "path": "evidence/look/tex/none.png"}, "file not found"),
               ({**planar, "path": "evidence/note.txt"}, "must be one of ['.png', '.jpg', '.jpeg']"),
               ({**planar, "path": "evidence/look/tex/fake.png"}, "not a readable image"),
               ({**planar, "size": [0.5, 0]}, "size: invalid sign"),
               ({"path": "evidence/look/tex/two.png", "projection": "planar_xy"}, "missing fields ['size']"),
               ({**planar, "projection": "mesh"}, "unknown fields ['size']"),
               ({**planar, "projection": "box"}, "projection must be one of"),
               ({**planar, "scale": 2}, "unknown fields ['scale']")]
        for texture, message in bad:
            raw = {**ok, "materials": {"m": {"base_color_texture": texture, "source": "test"}}}
            with self.assertRaises(looks.LookError) as caught:
                looks.normalize(raw, "K01", scene_root=self.scene)
            self.assertIn(message, str(caught.exception))
            self.assertIn("evidence/look/K01.json.materials.m.base_color_texture", str(caught.exception))
        # a "mesh" texture on primitives: box projection instead, reported
        look_file(self.scene, "K01", {"m": {"base_color_texture": {"path": "evidence/look/tex/two.png", "projection": "mesh"},
                                            "source": "test"}},
                  [{"geoms": "door_*", "material": "m"}])
        code, out, err = run_render("check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertIn("uses projection 'mesh' but these geoms have no texture coordinates (box projection used): 4 geom(s)", out)
        self.assertIn("texture evidence/look/tex/two.png: 64x64 px, box, tile 1 x 1 m (texel 16 x 16 mm) on 4 geom(s)", out)

    def test_texture_render_bundle_and_ars_profile(self):
        import argparse
        import tempfile
        from types import SimpleNamespace
        from PIL import Image
        from ars.agent_workflows_verified.scene_tools import render
        from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod, looks, uv
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        textured_door(self.scene)
        code, out, err = run_render("shot", "--camera", "front", "--no-scan", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        line = [l for l in out.splitlines() if l.startswith("details: ")][-1]
        sheet = json.loads(Path(line[len("details: "):]).read_text())["views"][0]["sheet"]
        upper, lower, n_up, n_low = door_halves(self.scene, Image.open(sheet.replace(".png", "_render.png")))
        self.assertGreater(min(n_up, n_low), 500)
        self.assertGreater(upper[0], 3 * upper[1])  # WORKBENCH: image top up on the door front
        self.assertGreater(lower[1], 3 * lower[0])
        code, out, err = run_render("check", "--scene", str(self.scene))
        self.assertIn("texture evidence/look/tex/two.png: 64x64 px, planar_yz, tile 0.596 x 0.534 m (texel 9.3 x 8.3 mm) on 1 geom(s)", out)
        self.assertNotIn("dark tint", out)  # white and 0.5 grey multipliers: silent
        mean = [float(c) for c in uv.mean_linear(self.scene / "evidence/look/tex/two.png")]
        look_path = self.scene / "evidence/look/K01.json"
        original = look_path.read_text()
        dark = json.loads(original)
        dark["materials"]["tiles"]["base_color"] = [0.14, 0.145, 0.16]
        look_path.write_text(json.dumps(dark))
        code, out, err = run_render("check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)  # advice only
        product = ", ".join(f"{f * m:.3f}" for f, m in zip((0.14, 0.145, 0.16), mean))
        self.assertIn(f"dark tint (advice): K01/tiles: base_color [0.140, 0.145, 0.160] x evidence/look/tex/two.png mean "
                      f"[{', '.join(f'{m:.3f}' for m in mean)}] = [{product}] on 1 geom(s)", out)
        look_path.write_text(original)

        ws = Workspace(self.scene)
        _, _, geometry = render._load(argparse.Namespace(), ws)
        mats = bundle_mod.materials(geometry)
        by = {g.label: m for g, m in zip(geometry.geoms, mats)}
        self.assertEqual(by["K01/door_panel"]["base_color"], [1.0, 1.0, 1.0])  # texture shown as it is
        self.assertEqual(by["K01/top"]["base_color"], [0.5, 0.5, 0.5])
        groups = [g for g in bundle_mod.groups(geometry, mats) if g["uvs"] is not None]
        self.assertEqual(sorted(l for g in groups for l in g["labels"]), ["K01/door_panel", "K01/top"])
        with tempfile.TemporaryDirectory() as d:
            bundle_mod.write_obj(Path(d) / "door.obj", groups[0]["vertices"], groups[0]["faces"], groups[0]["uvs"])
            text = (Path(d) / "door.obj").read_text().splitlines()
            self.assertEqual(sum(l.startswith("vt ") for l in text), 3 * len(groups[0]["faces"]))
            self.assertIn(f"f {groups[0]['faces'][1][0] + 1}/4/2 ", "\n".join(text))
        code, out, err = run_render("export-blender", "--camera", "front", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        folder = Path([l for l in out.splitlines() if l.startswith("bundle: ")][0][len("bundle: "):]).parent
        meta = json.loads((folder / "bundle.json").read_text())["meshes"]
        arrays = np.load(folder / "meshes.npz")
        textured = [i for i, m in enumerate(meta) if m["material"].get("base_color_texture")]
        self.assertEqual(len(textured), 2)
        for i in textured:
            self.assertEqual(arrays[f"uv{i}"].shape, (len(arrays[f"f{i}"]), 3, 2))

        path, profile, expected, notes = render.ars_appearance(ws)
        rule = {r["shapes"]: r for r in profile["materials"]}
        door = rule["K01/k01/worldbody/carcass/door/door[-_]panel"]
        self.assertEqual(door["base_color_texture"], {"path": str((self.scene / "evidence/look/tex/two.png").resolve()),
                                                      "projection": "planar_yz", "size": [0.596, 0.534], "offset": [0.5, 0.5]})
        self.assertEqual(door["base_color"], [1.0, 1.0, 1.0])
        top = rule["K01/k01/worldbody/carcass/top"]
        self.assertEqual(top["base_color_texture"], {"path": str((self.scene / "evidence/look/tex/two.png").resolve()),
                                                     "projection": "planar_xy", "size": [0.1, 0.1], "offset": [0.5, 0.5]})
        self.assertEqual(top["base_color"], [0.5, 0.5, 0.5])
        self.assertEqual(expected["K01/k01/worldbody/carcass/door/door_panel"]["textures"]["base_color_texture"]["projection"],
                         "planar_yz")
        self.assertEqual(expected["K01/k01/worldbody/carcass/top"]["textures"]["base_color_texture"]["projection"], "planar_xy")
        self.assertNotIn("mean colour times the base colour", " ".join(notes))
        # a planar texture on a geom ARS does not draw in its own frame (a sphere): the mean colour times the base colour
        ball = SimpleNamespace(label="K01/ball", kind="sphere", texcoord=None, rgba=[1.0, 1.0, 1.0, 1.0], extra={})
        body = looks._body(ball, by["K01/top"])
        self.assertNotIn("base_color_texture", body)
        np.testing.assert_allclose(body["base_color"], np.array(uv.mean_linear(self.scene / "evidence/look/tex/two.png")) * 0.5,
                                   atol=1e-6)
        self.assertTrue(looks.ars_texture_exact(geometry.geoms[[g.label for g in geometry.geoms].index("K01/door_panel")],
                                                by["K01/door_panel"]["base_color_texture"]))

    def test_ars_label_uses_the_mjcf_model_name(self):
        from ars.agent_workflows_verified.scene_tools.rendering import geometry, looks
        label = lambda: looks.ars_label(next(g for g in geometry.load(self.scene).geoms if g.label == "K01/door_grip"))
        self.assertEqual(label(), "K01/k01/worldbody/carcass/door/door_grip")  # <mujoco model="k01">
        xml = self.scene / "k01" / "k01.xml"
        xml.write_text(xml.read_text().replace('<mujoco model="k01">', "<mujoco>"))
        self.assertEqual(label(), "K01/worldbody/carcass/door/door_grip")  # Newton leaves the segment out

    def test_ars_shape_colour(self):
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        colour = lambda: next(g for g in geometry.load(self.scene).geoms if g.label == "K01/door_grip").extra["ars_color"]
        self.assertIsNone(colour())  # no rgba written: ARS picks a palette colour, so the profile must give one
        xml = self.scene / "k01" / "k01.xml"
        xml.write_text(xml.read_text().replace('name="door_grip"', 'name="door_grip" rgba="0.1 0.2 0.3 1"'))
        np.testing.assert_allclose(colour(), srgb_to_linear([0.1, 0.2, 0.3]), rtol=1e-6)  # MJCF rgba is sRGB
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        grip = next(g for g in geometry.load(self.scene).geoms if g.label == "K01/door_grip")
        np.testing.assert_allclose(grip.rgba, [*srgb_to_linear([0.1, 0.2, 0.3]), 1.0], rtol=1e-6)

    def test_colour_pick_against_a_white(self):
        """rec video colour: albedo = 0.78 x linear object / linear white, a suggested exposure_ev, every field tagged."""
        from PIL import Image
        pixels = np.zeros((40, 80, 3), np.uint8)
        pixels[:, :40] = (200, 200, 200)
        pixels[:, 40:] = (180, 60, 30)
        path = self.scene / "colour-frame.png"
        Image.fromarray(pixels).save(path)
        code, out, err = run_rec("video", "colour", str(path), "--white", "0,0,40,40", "--region", "cloth=40,0,80,40")
        self.assertEqual(code, 0, err)
        row = json.loads(out)
        white = np.asarray(srgb_to_linear([200 / 255] * 3))
        np.testing.assert_allclose(row["objects"]["cloth"]["albedo"],
                                   0.78 * np.asarray(srgb_to_linear([180 / 255, 60 / 255, 30 / 255])) / white, atol=1e-4)
        self.assertAlmostEqual(row["exposure_ev"], math.log2(white[0] / 0.78), places=3)  # lit by display white
        self.assertEqual(row["notes"], [])

        def paths(value, prefix=""):
            for key, child in value.items():
                yield f"{prefix}.{key}" if prefix else key
                if isinstance(child, dict):
                    yield from paths(child, f"{prefix}.{key}" if prefix else key)
        patterns = [k.split(".") for k in row["tags"]]
        tagged = lambda p: any(len(q) == len(p) and all(a in ("*", b) for a, b in zip(q, p)) for q in patterns)
        self.assertEqual([p for p in paths({k: v for k, v in row.items() if k != "tags"}) if not tagged(p.split("."))], [])
        code, _, err = run_rec("video", "colour", str(path), "--white", "0,0,90,40", "--region", "cloth=40,0,80,40")
        self.assertNotEqual(code, 0)
        code, _, err = run_rec("video", "colour", str(path), "--white", "0,0,a,40", "--region", "cloth=40,0,80,40")
        self.assertNotEqual(code, 0)
        self.assertIn("pixel numbers", err)
        code, _, err = run_rec("video", "colour", str(path), "--white", "0,0,40,40", "--region", "cloth=40,0,80,40",
                               "--region", "cloth=40,0,60,40")
        self.assertNotEqual(code, 0)
        self.assertIn("given twice", err)

    def test_many_material_rules(self):
        """T32: 452 rules crashed VIS-05 against a 256-rule cap that no renderer has; a profile of any size validates."""
        from types import SimpleNamespace
        from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod, looks
        from ars.base.contracts.render.appearance import material_for, validate_appearance
        geoms = [geo_mod.Geom(f"A/g{i}", "A", "A/b", None, None, [0.5, 0.5, 0.5, 1.0], True, extra={"ars_tail": f"worldbody/b/g{i}"})
                 for i in range(300)]
        mats = [{"base_color": [i / 300, 0.5, 0.5], "alpha": 1.0, "roughness": 0.8, "metallic": 0.0,
                 "emission_color": [0, 0, 0], "emission_strength": 0.0} for i in range(300)]
        profile, expected, _ = looks.ars_profile(SimpleNamespace(geoms=geoms, objects=["A"]), mats)
        self.assertEqual(len(profile["materials"]), 300)  # 299 per-geom exceptions and the object default
        self.assertIsNone(material_for(profile, "loader/ur5/worldbody/shoulder/cap"))
        self.assertEqual(len(expected), 300)
        valid = validate_appearance(profile)
        self.assertEqual(len(valid["materials"]), 300)
        self.assertAlmostEqual(material_for(valid, "A/worldbody/b/g299")["base_color"][0], 299 / 300, places=5)

    def test_commit_and_vis04(self):
        from ars.agent_workflows_verified.scene_tools import rec
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, head
        ws = Workspace(self.scene)
        _, verdicts = run_modules(self.scene, "static")
        self.assertEqual(pick(verdicts, "VIS-04", "K01")[0]["verdict"], "n/a")
        base = head(self.scene)
        look_file(self.scene, "K01", {"steel": {"metallic": 1.0, "source": "observed"}}, [{"geoms": "door_*", "material": "steel"}])
        code, out, err = run_rec("edit", "-m", "look", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertEqual(rec.changed_objects(ws, base, head(self.scene)), ["K01"])
        _, verdicts = run_modules(self.scene, "static")
        vis04 = pick(verdicts, "VIS-04", "K01")[0]
        self.assertEqual((vis04["verdict"], vis04["measure"]), ("pass", {"shown_geoms_per_material": {"steel": 4}, "textures": []}))
        self.assertEqual(pick(verdicts, "GEN-06")[0]["verdict"], "pass")
        textured_door(self.scene)  # the texture is committed with the look file; GEN-06 accepts it
        code, out, err = run_rec("edit", "-m", "textured look", "--no-check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        _, verdicts = run_modules(self.scene, "static")
        vis04 = pick(verdicts, "VIS-04", "K01")[0]
        self.assertEqual((vis04["verdict"], vis04["measure"]["textures"]), ("pass", ["evidence/look/tex/two.png"]))
        self.assertEqual(pick(verdicts, "GEN-06")[0]["verdict"], "pass", pick(verdicts, "GEN-06"))
        texture_png(self.scene / "evidence" / "look" / "tex" / "other.png")
        (self.scene / ".gitignore").write_text((self.scene / ".gitignore").read_text() + "\nevidence/look/tex/other.png\n")
        look_file(self.scene, "K01", {"m": {"base_color_texture": {"path": "evidence/look/tex/other.png", "projection": "planar_xy",
                                                                 "size": [0.3, 0.3]}, "source": "test"}},
                  [{"geoms": "*", "material": "m"}])
        code, out, err = run_rec("edit", "-m", "texture left out", "--no-check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        vis04 = pick(run_modules(self.scene, "static")[1], "VIS-04", "K01")[0]
        self.assertEqual(vis04["verdict"], "fail")
        self.assertIn("texture evidence/look/tex/other.png is not committed", vis04["reason"])
        look_file(self.scene, "K01", {"steel": {"metallic": 1.0, "source": "observed"}}, [{"geoms": "handle", "material": "steel"}])
        code, out, err = run_rec("edit", "-m", "bad look", "--no-check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        vis04 = pick(run_modules(self.scene, "static")[1], "VIS-04", "K01")[0]
        self.assertEqual(vis04["verdict"], "fail")
        self.assertIn("'handle' matches no geom of K01", vis04["reason"])


    def test_vis11_look_coverage(self):
        from unittest.mock import patch
        from ars.agent_workflows_verified.checks import static
        def vis11():
            code, out, err = run_rec("edit", "-m", "look", "--no-check", "--scene", str(self.scene))
            return pick(run_modules(self.scene, "static")[1], "VIS-11", "K01")[0]
        bare = vis11()  # no look file: the cabinet's panels show only their MJCF colour
        self.assertEqual(bare["verdict"], "fail", bare)
        self.assertTrue(bare["measure"]["bare_geoms"])
        self.assertIn("show only a colour", bare["reason"])
        look_file(self.scene, "K01", {"wood": {"roughness": 0.6, "base_color": [0.5, 0.35, 0.2], "source": "observed"}},
                  [{"geoms": "*", "material": "wood"}])
        good = vis11()
        self.assertEqual((good["verdict"], good["measure"]["bare_geoms"], good["measure"]["flat_geoms"]), ("pass", [], []), good)
        self.assertEqual(good["measure"]["metallic_max"], 0.)  # metal is read from the look file, never from names
        look_file(self.scene, "K01", {"wood": {"roughness": 0.6, "source": "observed"},
                                      "steel": {"metallic": 1.0, "roughness": 0.2, "source": "observed"}},
                  [{"geoms": "door_*", "material": "steel"}, {"geoms": "*", "material": "wood"}])
        metal = vis11()
        self.assertEqual((metal["verdict"], metal["measure"]["metallic_max"]), ("pass", 1.0), metal)
        # Without evidence/look/ground.json, VIS-04 and VIS-11 emit no ground verdict (no new blocking gate).
        verdicts_no_ground = run_modules(self.scene, "static")[1]
        self.assertEqual([v for v in verdicts_no_ground if v["id"] == "VIS-04" and v["target"] == "ground"], [])
        self.assertEqual([v for v in verdicts_no_ground if v["id"] == "VIS-11" and v["target"] == "ground"], [])
        # With a textured evidence/look/ground.json, VIS-04 and VIS-11 count ground and pass.
        from PIL import Image
        gtex = self.scene / "evidence" / "look" / "tex" / "ground" / "tile.png"
        gtex.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (180, 170, 160)).save(gtex)
        look_file(self.scene, "ground", {
            "tile": {"base_color": [0.7, 0.7, 0.7], "roughness": 0.7, "source": "frame 1",
                     "base_color_texture": {"path": "evidence/look/tex/ground/tile.png",
                                            "projection": "planar_xy", "size": [1.0, 1.0]}}},
            [{"geoms": "*", "material": "tile"}])
        code, out, err = run_rec("edit", "-m", "ground look", "--no-check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        verdicts_ground = run_modules(self.scene, "static")[1]
        self.assertEqual(pick(verdicts_ground, "VIS-04", "ground")[0]["verdict"], "pass")
        self.assertEqual(pick(verdicts_ground, "VIS-11", "ground")[0]["verdict"], "pass")
        (self.scene / "evidence" / "look" / "ground.json").unlink()
        gtex.unlink()
        run_rec("edit", "-m", "remove ground look", "--no-check", "--scene", str(self.scene))
        with patch.object(static, "SURFACE_NAMES", static.re.compile("door")):  # the doors named like a wall: no texture
            flat = vis11()
            self.assertEqual(flat["verdict"], "fail")
            self.assertTrue(all(name.startswith("door") for name in flat["measure"]["flat_geoms"]), flat)


class RenderCabinet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box, cls.scene = build("good")

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def summary(self, stdout):
        line = [l for l in stdout.splitlines() if l.startswith("details: ")][-1]
        return json.loads(Path(line[len("details: "):]).read_text(encoding="utf-8"))

    def test_geometry_states(self):
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        closed = geometry.load(self.scene, ground=False)
        opened = geometry.load(self.scene, state="open", ground=False)
        self.assertEqual(closed.joints, {"K01/door_hinge": 0.0, "K01/drawer_slide": 0.0})
        self.assertEqual(opened.joints, {"K01/door_hinge": -1.75, "K01/drawer_slide": 0.36})
        custom = geometry.load(self.scene, joints={"K01/drawer_slide": 0.2}, ground=False)
        self.assertEqual(custom.joints["K01/drawer_slide"], 0.2)
        lo, hi = closed.object_aabbs()["K01"]
        np.testing.assert_allclose(lo, np.asarray(POSITION) + [-0.25, -0.3, 0.0], atol=1e-6)
        np.testing.assert_allclose(hi, np.asarray(POSITION) + [0.305, 0.3, 0.8], atol=1e-6)  # x: door grip
        with self.assertRaises(ValueError):
            geometry.load(self.scene, joints={"K01/nope": 1.0})
        ground = [g for g in geometry.load(self.scene).geoms if g.object == "ground"][0]
        scene_json = json.loads((self.scene / "scene.json").read_text())
        np.testing.assert_allclose(ground.vertices[:, 2], scene_json["ground_height"] - geometry.GROUND_DROP_M)

    def test_shot_frame_matches_scan(self):
        code, out, err = run_render("shot", "--frame", "10", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertLessEqual(len(out.splitlines()), 10)
        s = self.summary(out)
        view = s["views"][0]
        self.assertTrue(Path(view["sheet"]).is_file())
        self.assertTrue(Path(view["sheet"].replace(".png", "_render.png")).is_file())
        self.assertEqual(view["size"], [160, 120])  # 50 % of the 320 x 240 frame
        self.assertTrue(view["backface_cull"])  # frame 10 looks from outside the cabinet's box
        k01 = view["objects"]["K01"]
        self.assertGreater(k01["pixels"], 500)
        self.assertLess(k01["median_abs_m"], 0.005)  # the synthetic scan is the cabinet's outer surface
        area = [l for l in out.splitlines() if l.startswith("largest objects first")]
        share = k01["pixels"] / (view["size"][0] * view["size"][1])
        self.assertEqual(len(area), 1, out)
        self.assertIn(f"K01 {share:.1%}, {k01['beyond_tol']:.0%} off", area[0])
        events = [json.loads(l) for l in (self.scene / ".recon" / "trajectory.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["kind"], "render")
        code, out, _ = run_rec("note", "-m", "after render", "--scene", str(self.scene))
        self.assertEqual(code, 0)  # the scene tree stayed clean (render writes nothing into the repository)

    def test_projection_matches_frame(self):
        """The rendered silhouette sits where lib.project puts the cabinet's corners."""
        from PIL import Image
        code, out, err = run_render("shot", "--frame", "10", "--percentage", "100", "--no-scan", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        img = np.asarray(Image.open(self.summary(out)["views"][0]["sheet"].replace(".png", "_render.png")))
        mask = np.any(np.abs(img.astype(int) - [48, 48, 52]) > 3, axis=2)
        from ars.agent_workflows_verified.scene_tools.rendering import geometry
        g = geometry.load(self.scene, only="K01", ground=False)
        pts = np.concatenate([x.vertices for x in g.geoms])
        frame = next(f for f in json.loads((self.box.inputs / "cameras.json").read_text())["frames"] if f["frame_id"] == 10)
        uv, _ = project(np.array(frame["intrinsic_matrix"]), np.array(frame["camera_to_world_opencv"]), pts)
        ys, xs = np.nonzero(mask[:, :])
        # the ground quad is also drawn, so compare the top edge (highest cabinet point) only
        top_proj = uv[:, 1].min()
        top_mask = ys[(xs > uv[:, 0].min() + 2) & (xs < uv[:, 0].max() - 2)].min()
        self.assertLess(abs(top_mask - top_proj), 1.5)

    def test_video_only_recovered_camera_renders_a_real_frame(self):
        from ars.agent_workflows_verified.scene_tools.workspace import dump_json, load_json
        from ars.agent_workflows_verified.scene_tools.lib import sha256_file
        config_path = self.scene / '.recon/workspace.json'
        config = load_json(config_path)
        camera = self.scene / 'evidence/recovered-cameras.json'
        camera.write_bytes(Path(config['inputs']['cameras']).read_bytes())
        config['inputs']['cameras'] = None
        dump_json(config_path, config)
        dump_json(self.scene / 'evidence/video.json', {'cameras': {'path': 'evidence/recovered-cameras.json',
                                                                'sha256': sha256_file(camera)}})
        before = config_path.read_bytes()
        code, out, err = run_render('shot', '--frame', '10', '--no-scan', '--scene', str(self.scene))
        self.assertEqual(code, 0, err)
        view = self.summary(out)['views'][0]
        self.assertEqual(view['size'], [160, 120])
        self.assertTrue(Path(view['sheet']).is_file())
        from PIL import Image
        pixels = np.asarray(Image.open(view['sheet'].replace('.png', '_render.png')))
        self.assertGreater(np.count_nonzero(np.any(np.abs(pixels.astype(int) - [48, 48, 52]) > 3, axis=2)), 500)
        self.assertEqual(config_path.read_bytes(), before)
        camera.write_bytes(camera.read_bytes() + b'\n')
        code, _, err = run_render('shot', '--frame', '10', '--no-scan', '--scene', str(self.scene))
        self.assertEqual(code, 2)
        self.assertIn('evidence hash mismatch', err)

    def test_orbit_top_and_open_state(self):
        # --top was replaced by --view top with no compatibility shim.
        bad, _, _ = run_render("shot", "--top", "--scene", str(self.scene))
        self.assertEqual(bad, 2)
        code, out, err = run_render("shot", "--orbit", "K01:2", "--view", "top", "--beside", "10",
                                    "--state", "open", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        s = self.summary(out)
        self.assertEqual([v["name"] for v in s["views"]], ["orbit_K01_0", "orbit_K01_1", "view"])
        self.assertTrue(all(v["backface_cull"] for v in s["views"][:2]))
        self.assertEqual(s["views"][-1]["frame"], 10)
        self.assertTrue(Path(s["out"]).resolve().is_relative_to((self.scene / ".agent" / "renders").resolve()))
        self.assertEqual(s["joints"]["K01/drawer_slide"], 0.36)

    def test_parts_and_labels(self):
        """--parts draws role outlines and the hinge axis where the cabinet's door hinge projects; --label writes names."""
        from PIL import Image
        from ars.agent_workflows_verified.scene_tools.rendering import geometry, parts
        g = geometry.load(self.scene, ground=False)
        hinge = next(a for a in g.axes if a["name"] == "K01/door_hinge")
        self.assertEqual(hinge["type"], "hinge")
        np.testing.assert_allclose(hinge["anchor"][:2], np.asarray(POSITION[:2]) + [0.25, -0.3], atol=1e-9)
        self.assertAlmostEqual(abs(hinge["axis"][2]), 1.0)
        self.assertIn("K01/door", hinge["bodies"])
        self.assertNotIn("K01/carcass", hinge["bodies"])
        argv = ("shot", "--frame", "10", "--percentage", "100", "--no-scan", "--scene", str(self.scene))
        code, out, err = run_render(*argv, "--parts", "--label")
        self.assertEqual(code, 0, err)
        s = self.summary(out)
        self.assertEqual(s["label"], "*")
        self.assertEqual(s["parts"], sorted(set(parts.ROLES) | {"hinge"}))
        sheet = np.asarray(Image.open(s["views"][0]["sheet"]).convert("RGB")).astype(int)
        W, H = s["views"][0]["size"]
        tile = sheet[H:2 * H, W:2 * W]  # photo | render / outlines | parts
        magenta = np.all(tile == parts.HINGE_COLOR, axis=2)
        yellow = np.all(tile == parts.ROLE_COLORS["handle"], axis=2)
        self.assertGreater(magenta.sum(), 20)
        self.assertGreater(yellow.sum(), 5)
        frame = next(f for f in json.loads((self.box.inputs / "cameras.json").read_text())["frames"] if f["frame_id"] == 10)
        K, c2w = np.array(frame["intrinsic_matrix"]), np.array(frame["camera_to_world_opencv"])
        (u_hinge, _), = project(K, c2w, np.array([[hinge["anchor"][0], hinge["anchor"][1], 0.27]]))[0]
        (u_grip, _), = project(K, c2w, np.array([np.asarray(POSITION) + [0.3, 0.25, 0.36]]))[0]
        self.assertLess(abs(np.nonzero(magenta)[1].mean() - u_hinge), 4)
        self.assertLess(abs(np.nonzero(yellow)[1].mean() - u_grip), 6)
        self.assertGreater(abs(u_hinge - u_grip), 30)  # the hinge is on the side away from the handle
        code, out, err = run_render(*argv, "--parts", "handle")
        self.assertEqual(code, 0, err)
        plain = np.asarray(Image.open(self.summary(out)["views"][0]["sheet"]).convert("RGB")).astype(int)
        self.assertEqual(int(np.all(plain[H:2 * H, W:2 * W] == parts.HINGE_COLOR, axis=2).sum()), 0)
        self.assertGreater(np.abs(plain[H:2 * H, :W] - sheet[H:2 * H, :W]).sum(), 0)  # outlines tile: names only with --label

    def test_errors_are_one_line(self):
        for argv, message in ((("shot", "--joint", "K01/nope=1"), "unknown joints"),
                              (("shot", "--parts", "knob"), "unknown roles"),
                              (("shot", "--camera", "nope"), "no camera"),
                              (("shot", "--frame", "99"), "unknown frame")):
            code, _, err = run_render(*argv, "--scene", str(self.scene))
            self.assertEqual(code, 2)
            self.assertIn(message, err)

    def test_check_camera_from_frame_and_export(self):
        code, out, err = run_render("camera-from-frame", "20", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["short"], {"name": "frame_20", "frame": 20})
        code, out, err = run_render("check", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        self.assertIn("absent (defaults)", out)
        self.assertIn("NYX not configured", out)
        code, out, err = run_render("export-blender", "--frame", "10", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        bundle = Path(out.splitlines()[0][len("bundle: "):])
        data = json.loads(bundle.read_text())
        self.assertEqual(data["cameras"][0]["name"], "frame_10")
        self.assertIn("rotation_euler_deg", data["cameras"][0])
        self.assertTrue((bundle.parent / "meshes.npz").is_file())
        self.assertIn("no blender in env config", out)
        # meshes keep their object (Blender collections); --hide marks geoms by object or object/geom label
        self.assertEqual({m["object"] for m in data["meshes"]}, {"K01", "ground"})
        self.assertFalse(any(m["hidden"] for m in data["meshes"]))
        # one mesh per body: the door and the drawer are separate from the carcass
        bodies = [m["body"] for m in data["meshes"] if m["object"] == "K01"]
        self.assertEqual(len(bodies), len(set(bodies)))
        self.assertGreaterEqual(len(bodies), 3)
        doors = sorted(label for m in data["meshes"] for label in m["labels"] if "door" in label.split("/")[-1])
        code, out, err = run_render("export-blender", "--frame", "10", "--hide", "K01/*door*", "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        data = json.loads(Path(out.splitlines()[0][len("bundle: "):]).read_text())
        hidden = sorted(label for m in data["meshes"] if m["hidden"] for label in m["labels"])
        self.assertTrue(doors)
        self.assertEqual(hidden, doors)
        self.assertTrue(any(not m["hidden"] and m["object"] == "K01" for m in data["meshes"]))
        self.assertIn("hidden in Blender", out)
        code, out, err = run_render("export-blender", "--frame", "10", "--hide", "ceiling*", "--scene", str(self.scene))
        self.assertEqual(code, 2)
        self.assertIn("--hide matches no object", err)


class CommitCheck(unittest.TestCase):
    """rec script/edit render the changed objects' modelling frames after the commit and print their deviation."""

    def setUp(self):
        self.box, self.scene = build("good")
        self.addCleanup(self.box.cleanup)

    def edit(self, *extra, views=None, dx=0.0):
        sidecar = self.scene / "evidence" / "k01.json"
        if views is not None:
            data = json.loads(sidecar.read_text())
            data["views"] = views
            sidecar.write_text(json.dumps(data, indent=1))
        if dx:
            scene = json.loads((self.scene / "scene.json").read_text())
            scene["objects"][0]["position"][0] += dx
            (self.scene / "scene.json").write_text(json.dumps(scene, indent=1))
        code, out, err = run_rec("edit", "-m", "check", *extra, "--scene", str(self.scene))
        self.assertEqual(code, 0, err)
        return out

    @staticmethod
    def k01_line(out):
        return [l.strip() for l in out.splitlines() if l.strip().startswith("K01:")]

    def test_changed_objects(self):
        from ars.agent_workflows_verified.scene_tools import rec
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, head
        ws = Workspace(self.scene)
        base = head(self.scene)
        self.edit("--no-check", views={"10": "check"})
        self.assertEqual(rec.changed_objects(ws, base, head(self.scene)), ["K01"])  # sidecar only
        base = head(self.scene)
        spec = {"schema": spec_mod.SCHEMA, "cameras": [{"name": "front", "frame": 10}]}
        (self.scene / "evidence" / "render.json").write_text(json.dumps(spec))
        out = self.edit()
        self.assertEqual(rec.changed_objects(ws, base, head(self.scene)), [])  # render.json belongs to no object
        self.assertNotIn("deviation", out)

    def test_deviation_after_commit(self):
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        out = self.edit(dx=0.001)  # the fixture sidecar lists no views: nothing is rendered
        self.assertIn('no modelling frames (sidecar "views") for: K01', out)
        self.assertNotIn("deviation of changed objects", out)
        out = self.edit(views={"20": "check", "10": "build"})
        self.assertEqual(sum(l.startswith("deviation of changed objects") for l in out.splitlines()), 1, out)
        first = self.k01_line(out)
        self.assertEqual(len(first), 1, out)
        self.assertIn("frames 10,20", first[0])  # build frames first
        self.assertNotIn("before:", first[0])
        events = [json.loads(l) for l in (self.scene / ".recon" / "trajectory.jsonl").read_text().splitlines()]
        self.assertEqual((events[-1]["kind"], events[-1]["trigger"], events[-1]["engine"]), ("render", "commit", "WORKBENCH"))
        history = json.loads((Workspace(self.scene).output_root / "renders" / "commit_check.json").read_text())
        self.assertEqual(history["K01"]["frames"], [10, 20])
        moved = self.k01_line(self.edit(dx=0.1))  # 10 cm off the scan
        self.assertEqual(len(moved), 1)
        self.assertIn("before:", moved[0])
        off = [int(l.split("% off")[0].rsplit(" ", 1)[1]) for l in (first[0], moved[0])]
        self.assertGreater(off[1], off[0] + 20, (first, moved))
        self.assertNotIn("deviation", self.edit("--no-check", dx=0.1))


class RenderSidecar(unittest.TestCase):
    """evidence/render.json holds cameras and shot settings: checkers ignore it, lights and materials in it are refused."""

    def test_gen06_and_render_json(self):
        box, scene = build("good")
        try:
            (scene / "evidence" / "stray.hdr").write_bytes(b"#?RADIANCE\n")
            spec = {"schema": spec_mod.SCHEMA, "cameras": [{"name": "front", "location": [3.0, 0.5, 1.0], "look_at": "K01"}]}
            (scene / "evidence" / "render.json").write_text(json.dumps(spec))
            code, _, err = run_rec("edit", "-m", "render sidecar", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            _, verdicts = run_modules(scene, "static")
            gen06 = pick(verdicts, "GEN-06")[0]
            self.assertEqual(gen06["verdict"], "fail")
            self.assertEqual(gen06["measure"], ["unreferenced file evidence/stray.hdr"])
            self.assertEqual(pick(verdicts, "GEN-02", "K01")[0]["verdict"], "pass")
            code, out, err = run_render("check", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            self.assertIn("engine WORKBENCH, 1 camera(s)", out)
            self.assertIn(f"lighting (NYX, export-blender): {light_mod.LABEL}", out)
            code, out, err = run_render("shot", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            self.assertIn("front.png", out)
            (scene / "evidence" / "render.json").write_text(json.dumps({**spec, "lights": [{"name": "key", "type": "SUN"}]}))
            code, out, err = run_render("check", "--scene", str(scene))
            self.assertNotEqual(code, 0)
            self.assertIn("render.json: lights no longer exist: set the scene's lighting with ars_scene_set_lighting", out + err)
        finally:
            box.cleanup()


@unittest.skipUnless(os.environ.get("RECON_INTEGRATION_ENV"), "set RECON_INTEGRATION_ENV to an env.json with blender")
class BlenderIntegration(unittest.TestCase):
    """Real Blender: the saved .blend reopens with metric units, the hidden part, one mesh per body and the inspection sun."""

    def test_export_reopens(self):
        env = json.loads(Path(os.environ["RECON_INTEGRATION_ENV"]).read_text())
        if not env.get("blender"):
            self.skipTest("env has no blender")
        box, scene = build("good")
        try:
            cfg = json.loads((scene / ".recon" / "workspace.json").read_text())
            cfg["env"]["blender"] = env["blender"]
            (scene / ".recon" / "workspace.json").write_text(json.dumps(cfg))
            spec = {"schema": spec_mod.SCHEMA, "render": {"engine": "NYX"},
                    "cameras": [{"name": "front", "location": [3.0, 0.5, 0.45], "look_at": "K01"}]}
            (scene / "evidence" / "render.json").write_text(json.dumps(spec))
            for engine in ("NYX", "WORKBENCH"):
                code, out, err = run_render("export-blender", "--camera", "all", "--engine", engine, "--hide", "K01/*door*",
                                            "--scene", str(scene))
                self.assertEqual(code, 0, err)
                self.assertIn("reopened in a new Blender: units METRIC x1, 1 camera(s), 1 light(s)", out)
                self.assertIn("hidden collections: K01 hidden", out)
                self.assertIn("external files: none", out)
                self.assertIn("running Blender, live log:", out)
                folder = Path([l for l in out.splitlines() if l.startswith("blend: ")][0][len("blend: "):]).parent
                v = json.loads((folder / "verify.json").read_text())
                self.assertIn("Blender", (folder / "blender.log").read_text(encoding="utf-8", errors="replace"))
                self.assertEqual(v["engine"], {"NYX": "CYCLES", "WORKBENCH": "BLENDER_WORKBENCH"}[engine])
                self.assertEqual((v["exposure"], v["lights"]), (0.0, [light_mod.SUN["name"]]))  # inspection lighting
                self.assertIn(f"lighting: {light_mod.LABEL}", out)
                bundle = json.loads((folder / "bundle.json").read_text())
                self.assertEqual(v["meshes"], len(bundle["meshes"]))
        finally:
            box.cleanup()


@unittest.skipUnless(os.environ.get("RECON_INTEGRATION_ENV"), "set RECON_INTEGRATION_ENV to an env.json with blender")
class BlenderTexture(unittest.TestCase):
    """Real Blender: the exported UVs and image put the texture the same way up as WORKBENCH, image packed."""

    def test_texture_way_up(self):
        env = json.loads(Path(os.environ["RECON_INTEGRATION_ENV"]).read_text())
        if not env.get("blender"):
            self.skipTest("env has no blender")
        from PIL import Image
        box, scene = build("good")
        try:
            cfg = json.loads((scene / ".recon" / "workspace.json").read_text())
            cfg["env"]["blender"] = env["blender"]
            (scene / ".recon" / "workspace.json").write_text(json.dumps(cfg))
            textured_door(scene, render={"engine": "NYX", "samples": 8, "denoise": False})
            code, out, err = run_render("export-blender", "--camera", "front", "--run", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            self.assertIn("external files: none", out)  # the image is packed
            folder = Path([l for l in out.splitlines() if l.startswith("blend: ")][0][len("blend: "):].split("; renders: ")[0]).parent
            upper, lower, n_up, n_low = door_halves(scene, Image.open(folder / "cycles" / "front.png"))
            self.assertGreater(min(n_up, n_low), 500)
            self.assertGreater(upper[0], 2 * upper[1], (upper, lower))
            self.assertGreater(lower[1], 2 * lower[0], (upper, lower))
        finally:
            box.cleanup()


@unittest.skipUnless(os.environ.get("RECON_INTEGRATION_ENV"), "set RECON_INTEGRATION_ENV to an env.json with render_python")
class NyxIntegration(unittest.TestCase):
    """Real gs-nyx: lit pixels sit on the ray-cast silhouette, and a sun-lit face has the brightness Blender would give."""

    def test_sun_lit_face(self):
        env = json.loads(Path(os.environ["RECON_INTEGRATION_ENV"]).read_text())
        if not env.get("render_python"):
            self.skipTest("env has no render_python")
        box, scene = build("good")
        try:
            cfg = json.loads((scene / ".recon" / "workspace.json").read_text())
            cfg["env"]["render_python"] = env["render_python"]
            (scene / ".recon" / "workspace.json").write_text(json.dumps(cfg))
            look_file(scene, "K01", {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 1.0, "source": "test"}},
                      [{"geoms": "*", "material": "m"}])
            # The camera looks down on the cabinet top. Expected linear value of that face under the inspection
            # lighting = albedo * (sun E / pi + sky radiance), sun E = 2 W/m^2 * cos 35 deg.
            spec = {"schema": spec_mod.SCHEMA, "render": {"engine": "NYX", "samples": 64, "resolution_percentage": 100},
                    "cameras": [{"name": "top", "location": [2.5, 0.5, 2.0], "look_at": "K01", "lens": 50,
                                 "resolution_x": 320, "resolution_y": 240}]}
            (scene / "evidence" / "render.json").write_text(json.dumps(spec))
            code, out, err = run_render("shot", "--camera", "top", "--no-scan", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            self.assertIn(f"lighting: {light_mod.LABEL}", out)
            from PIL import Image
            from ars.agent_workflows_verified.scene_tools.rendering import geometry, raycast
            line = [l for l in out.splitlines() if l.startswith("details: ")][-1]
            summary = json.loads(Path(line[len("details: "):]).read_text())
            self.assertEqual(summary["lighting"], light_mod.LABEL)
            img = np.asarray(Image.open(summary["views"][0]["sheet"].replace(".png", "_render.png"))).astype(float) / 255
            lin = np.where(img <= .04045, img / 12.92, ((img + .055) / 1.055) ** 2.4).mean(2)
            g = geometry.load(scene)  # same geometry as the shot, ground pad included
            caster = raycast.Caster(np.concatenate([x.vertices for x in g.geoms]),
                                    np.concatenate([x.faces + sum(len(y.vertices) for y in g.geoms[:i]) for i, x in enumerate(g.geoms)]),
                                    np.concatenate([np.full(len(x.faces), i) for i, x in enumerate(g.geoms)]))
            view = cam_mod.view(spec_mod.load(scene)["cameras"][0], 100, g.targets())
            _, ids, normals, _ = raycast.cast_view(caster, view)
            top = (ids == [x.label for x in g.geoms].index("K01/top")) & (normals[..., 2] > 0.99)
            self.assertGreater(top.sum(), 500)
            expected = 0.5 * (light_mod.SUN["energy"] * math.cos(math.radians(35)) / math.pi + light_mod.SKY)
            self.assertAlmostEqual(float(np.median(lin[top])), expected, delta=0.05)
        finally:
            box.cleanup()

    def test_texture_way_up(self):
        env = json.loads(Path(os.environ["RECON_INTEGRATION_ENV"]).read_text())
        if not env.get("render_python"):
            self.skipTest("env has no render_python")
        from PIL import Image
        box, scene = build("good")
        try:
            cfg = json.loads((scene / ".recon" / "workspace.json").read_text())
            cfg["env"]["render_python"] = env["render_python"]
            (scene / ".recon" / "workspace.json").write_text(json.dumps(cfg))
            textured_door(scene, render={"engine": "NYX", "samples": 16})
            code, out, err = run_render("shot", "--camera", "front", "--no-scan", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            line = [l for l in out.splitlines() if l.startswith("details: ")][-1]
            sheet = json.loads(Path(line[len("details: "):]).read_text())["views"][0]["sheet"]
            upper, lower, n_up, n_low = door_halves(scene, Image.open(sheet.replace(".png", "_render.png")))
            self.assertGreater(min(n_up, n_low), 500)
            self.assertGreater(upper[0], 2 * upper[1], (upper, lower))
            self.assertGreater(lower[1], 2 * lower[0], (upper, lower))
        finally:
            box.cleanup()

