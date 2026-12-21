"""Soft-goods templates (examples/soft-goods/softgoods/softgoods.py): every item at default and extreme params builds
on the CPU in under 60 s, keeps UVs and at most 5k triangles, matches its size, stays out of its support, and packs
into a checked scene object through the Blender export (rigid items also pass a drop probe). Drapes and hung items come
to rest (no vertex drifts more than 2 mm over the last 20 frames), stay where they started and hang over the edges.
On a scene object (a sofa of boxes and a mesh, a rack with cylinder rails, both turned and moved, a cushion on the
sofa) they read the collision geometry of the object and its neighbours from the scene and land on the named part when
placed at the object's pose. A multi-object, raised and offset OBJ support, sim_surface, a relative texture with
texture_tile, a relative scene path, and the refusals (a sheet too coarse for its rail, a drape that never comes to
rest, one that slides off) are covered too. A 2.5 m wall 5 cm behind the sofa back and a 2 m shelf 5 cm beside a desk
neither lift the drop height nor catch the sheet: it settles on the named part."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import struct
import tempfile
import time
import unittest
import zlib

import numpy as np
import trimesh

from ars.app.evaluation.assets import contract, drop_probe
from ars.base.process.blender import blender_threads
from ars.world.assets.build import blender, pack

SCRIPT = Path(__file__).resolve().parents[2] / "examples/soft-goods/softgoods/softgoods.py"
BOX = [0.9, 0.6, 0.45]
CASES = {  # first case of each item = its default size; the others are the extremes
    "pillow": dict(item="pillow", size=[0.45, 0.45, 0.14]),
    "pillow_small": dict(item="pillow", size=[0.2, 0.2, 0.06]),
    "seat_cushion": dict(item="pillow", size=[0.8, 0.6, 0.2], edge=6.0, pinch=0.03),
    "folded": dict(item="folded", size=[0.3, 0.25], fabric="terry"),
    "rag": dict(item="folded", size=[0.16, 0.14, 0.024], fabric="microfiber", layers=3),
    "folded_large": dict(item="folded", size=[0.6, 0.4], fabric="terry", layers=8),
    "drape": dict(item="drape", size=[1.3, 0.9], fabric="fleece", support=dict(box=BOX), offset=[0.05, 0.0, 0.2]),
    "drape_bed": dict(item="drape", size=[2.4, 2.0], fabric="terry", support=dict(box=[1.6, 0.9, 0.45])),
    "drape_small": dict(item="drape", size=[0.5, 0.5], fabric="jersey", support=dict(box=[0.3, 0.3, 0.4])),
    "drape_mesh": dict(item="drape", size=[0.9, 0.9], fabric="woven_cotton", support=dict(mesh="table.obj")),
    # the same OBJ already sitting in the run folder as support.obj (the name the template copies a support mesh to)
    "drape_mesh_here": dict(item="drape", size=[0.9, 0.9], fabric="woven_cotton", support=dict(mesh="support.obj")),
    "hung": dict(item="hung", size=[0.5, 0.7], fabric="terry", sim_surface=True),
    "hung_bath": dict(item="hung", size=[1.0, 1.6], fabric="terry", front=0.7),
    "hung_small": dict(item="hung", size=[0.3, 0.3], fabric="jersey", rail_radius=0.005),
    "drape_sofa_back": dict(item="drape", size=[1.2, 0.8], fabric="fleece", support=dict(object="sofa", part="back")),
    "drape_sofa_arm": dict(item="drape", size=[0.4, 0.5], fabric="terry", support=dict(object="sofa", part="arm"),
                           offset=[0.0, -0.15, 0.0]),
    "hung_rack": dict(item="hung", size=[0.4, 0.5], fabric="terry", rail=dict(object="rack", part="rail_top"),
                      offset=[0.1, 0.0, 0.0]),
    # a desk with a 2 m shelf 5 cm beside its top: the sheet's +x side runs into the shelf
    "drape_desk_shelf": dict(item="drape", size=[1.1, 0.8], fabric="fleece", support=dict(object="desk", part="top")),
}
ON_OBJECT = {"drape_sofa_back", "drape_sofa_arm", "hung_rack", "drape_desk_shelf"}
SOFA = """<mujoco model="sofa"><compiler angle="radian" meshdir="meshes"/><asset><mesh name="roll" file="roll.obj"/></asset>
<worldbody><body name="sofa">
<geom name="base" type="box" size="0.9 0.4 0.2" pos="0 0 0.2"/>
<geom name="back" type="box" size="0.9 0.1 0.3" pos="0 0.3 0.7"/>
<geom name="arm" type="mesh" mesh="roll" pos="0.85 -0.05 0.45"/>
<geom name="cover" type="box" size="0.9 0.4 0.2" pos="0 0 0.2" contype="0" conaffinity="0" group="1"/>
</body></worldbody></mujoco>"""
RACK = """<mujoco model="rack"><compiler angle="radian"/><worldbody><body name="rack">
<geom name="post_l" type="box" size="0.01 0.2 0.6" pos="-0.35 0 0.6"/>
<geom name="post_r" type="box" size="0.01 0.2 0.6" pos="0.35 0 0.6"/>
<geom name="rail_top" type="cylinder" size="0.008 0.35" pos="0 0 1.1" quat="0.707107 0 0.707107 0"/>
<geom name="rail_low" type="cylinder" size="0.008 0.35" pos="0 0 0.75" quat="0.707107 0 0.707107 0"/>
</body></worldbody></mujoco>"""
CUSHION = """<mujoco model="cushion"><worldbody><body name="cushion">
<geom name="pad" type="box" size="0.3 0.08 0.1" pos="0 0 0.1"/></body></worldbody></mujoco>"""
# a 2.5 m wall 5 cm behind the sofa back (the back drape's rear side runs into it)
WALL = """<mujoco model="wall"><worldbody><body name="wall">
<geom name="panel" type="box" size="1.2 0.05 1.25" pos="0 0.5 1.25"/></body></worldbody></mujoco>"""
DESK = """<mujoco model="desk"><worldbody><body name="desk">
<geom name="top" type="box" size="0.45 0.3 0.02" pos="0 0 0.73"/>
<geom name="leg0" type="box" size="0.02 0.02 0.355" pos="0.42 0.27 0.355"/>
<geom name="leg1" type="box" size="0.02 0.02 0.355" pos="-0.42 0.27 0.355"/>
<geom name="leg2" type="box" size="0.02 0.02 0.355" pos="0.42 -0.27 0.355"/>
<geom name="leg3" type="box" size="0.02 0.02 0.355" pos="-0.42 -0.27 0.355"/>
</body></worldbody></mujoco>"""
SHELF = """<mujoco model="shelf"><worldbody><body name="shelf">
<geom name="case" type="box" size="0.15 0.4 1.0" pos="0.65 0 1.0"/></body></worldbody></mujoco>"""
YAW30 = [0, 0, np.sin(np.pi / 12), np.cos(np.pi / 12)]  # xyzw
POSES = {"sofa": ([1.0, 2.0, 0.0], YAW30),
         "rack": ([-0.5, 0.3, 0.0], [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]),  # yaw 90 deg
         "wall": ([1.0, 2.0, 0.0], YAW30),
         "desk": ([2.5, -1.0, 0.0], [0, 0, 0, 1]), "shelf": ([2.5, -1.0, 0.0], [0, 0, 0, 1]),
         # on the sofa seat, in front of the back: a neighbour the back drape falls onto
         "cushion": ((np.asarray([1.0, 2.0, 0.0]) + np.array([[np.cos(np.pi / 6), -np.sin(np.pi / 6), 0],
                                                               [np.sin(np.pi / 6), np.cos(np.pi / 6), 0],
                                                               [0, 0, 1]]) @ [0, 0.12, 0.4]).tolist(), YAW30)}
# a raised, offset support of two objects (a table top and a box on it) in one OBJ
TABLE = [("top", [0.3, 0.1, 0.70], [0.9, 0.7, 0.74]), ("box", [0.7, 0.3, 0.74], [0.8, 0.4, 0.9])]


def fixture_scene(root):
    """scene.json with a sofa-like object (boxes + a mesh arm roll + a visual-only cover) and a rack-like object."""
    roll = trimesh.creation.cylinder(radius=0.09, height=0.8, sections=24)
    roll.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    (root / "sofa/meshes").mkdir(parents=True)
    roll.export(root / "sofa/meshes/roll.obj")
    objects = []
    for name, xml in (("sofa", SOFA), ("rack", RACK), ("cushion", CUSHION), ("wall", WALL), ("desk", DESK),
                      ("shelf", SHELF)):
        (root / name).mkdir(exist_ok=True)
        (root / name / f"{name}.xml").write_text(xml, encoding="utf-8")
        (root / "packs" / name).mkdir(parents=True)
        (root / "packs" / name / "semantics.json").write_text("{}", encoding="utf-8")
        (root / "packs" / name / "manifest.json").write_text(json.dumps(dict(
            schema_version=2, id=name, source="agent", entry=f"{name}/{name}.xml", semantics="semantics.json")))
        position, quaternion = POSES[name]
        objects.append(dict(name=name, pack=f"packs/{name}/manifest.json", pack_sha256="fixture", source_root=".",
                            position=position, quaternion=[float(q) for q in quaternion]))
    (root / "scene.json").write_text(json.dumps(dict(objects=objects, implicit_ground=True, ground_height=0.0)))
    lines = []
    for k, (name, lo, hi) in enumerate(TABLE):
        box = trimesh.creation.box(bounds=[lo, hi])
        lines += [f"o {name}"] + [f"v {x} {y} {z}" for x, y, z in box.vertices]
        lines += [f"f {a + 1 + 8 * k} {b + 1 + 8 * k} {c + 1 + 8 * k}" for a, b, c in box.faces]
    (root / "table.obj").write_text("\n".join(lines) + "\n")
    (root / "drape_mesh_here").mkdir()
    (root / "drape_mesh_here/support.obj").write_text("\n".join(lines) + "\n")


def png(path, size=8):
    """A small RGB checker PNG (no imaging library needed)."""
    rows = b"".join(b"\0" + b"".join(bytes([255 * ((x + y) % 2), 128, 64]) for x in range(size)) for y in range(size))
    chunk = lambda kind, data: (struct.pack(">I", len(data)) + kind + data
                                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def to_world(v, name):
    position, (x, y, z, w) = POSES[name]
    R = trimesh.transformations.quaternion_matrix([w, x, y, z])[:3, :3]
    return v @ R.T + position


def support_depth(v, folder):
    """Deepest vertex inside any collision geom of support.obj (each geom is convex), metres."""
    deepest, pieces, verts = 0.0, [], []
    for line in (folder / "support.obj").read_text().splitlines():  # one "o" per geom (trimesh would merge them)
        kind, *values = line.split()
        if kind == "o":
            pieces.append([])
        elif kind == "v":
            verts.append([float(x) for x in values])
        elif kind == "f":
            pieces[-1].append([int(x) - 1 for x in values])
    verts = np.asarray(verts)
    for faces in pieces:
        hull = trimesh.Trimesh(verts, faces).convex_hull
        n = hull.face_normals
        dist = v @ n.T - (hull.triangles[:, 0] * n).sum(1)
        inside = dist.max(1) < 0
        if inside.any():
            deepest = max(deepest, float(-dist[inside].max(1).min()))
    return deepest


def zup(glb):
    """GLB vertices (glTF Y up) in the template's Z-up frame, and whether every primitive has UVs."""
    geoms = list(trimesh.load(glb, force="scene").dump())
    v = np.concatenate([g.vertices for g in geoms])
    uv = all(getattr(g.visual, "uv", None) is not None and len(g.visual.uv) == len(g.vertices) for g in geoms)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), uv, sum(len(g.faces) for g in geoms), geoms


def box_depth(v, box, radius):
    """Deepest vertex inside the support box (bevelled by `radius` like the template's collider), metres."""
    half = np.asarray(box) / 2
    q = np.abs(v - [0, 0, half[2]]) - (half - radius)
    sdf = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - radius
    return max(0.0, -sdf.min())


def launch(folder, params):
    folder.mkdir(exist_ok=True)
    (folder / "params.json").write_text(json.dumps(params), encoding="utf-8")
    return subprocess.run([blender.executable(), *blender_threads(), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                           str(SCRIPT), "--", str(folder / "asset.glb"), str(folder / "params.json")],
                          capture_output=True, text=True, timeout=300, env=dict(os.environ, ARS_PYTHON=sys.executable))


def run(name, params, root):
    folder = root / name
    start = time.perf_counter()
    result = launch(folder, params)
    wall = time.perf_counter() - start
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return dict(wall=wall, report=json.loads((folder / "softgoods.json").read_text(encoding="utf-8")),
                glb=folder / "asset.glb", folder=folder)


class SoftGoodsTemplatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            blender.executable()
        except blender.BlenderError as exc:
            raise unittest.SkipTest(str(exc))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = root = Path(cls.tmp.name)
        fixture_scene(root)  # run folders sit below its scene.json, which the scene-object cases find by walking up
        with ThreadPoolExecutor(4) as pool:
            futures = {name: pool.submit(run, name, params, root) for name, params in CASES.items()}
            cls.results = {name: f.result() for name, f in futures.items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_template_builds_with_uvs_in_budget(self):
        for name, params in CASES.items():
            with self.subTest(name):
                r = self.results[name]
                v, uv, tris, _ = zup(r["glb"])
                report = r["report"]
                print(f"{name}: {r['wall']:.1f} s wall, {tris} tris, size {np.ptp(v, 0).round(3).tolist()}, "
                      f"{report.get('frames_run')} frames, drift {report.get('drift_mm')} mm, "
                      f"jitter {report.get('jitter_mm')} mm, mass {report['mass_kg']} kg")
                self.assertLess(r["wall"], 60)
                self.assertTrue(uv)
                self.assertLessEqual(tris, 5000)
                if params["item"] in ("drape", "hung"):  # at rest where it started, not sliding off
                    self.assertTrue(report["settled"])
                    self.assertLess(report["drift_mm"], 2.0)
                    if "folded_short_m" not in report:  # a sheet that starts folded down one side moves unevenly
                        self.assertLess(report["centre_shift_mm"], 20)

    def test_size_follows_params(self):
        for name, params in CASES.items():
            with self.subTest(name):
                v, _, _, geoms = zup(self.results[name]["glb"])
                size, ext = params["size"], np.ptp(v, 0)
                if name in ON_OBJECT:
                    continue  # their size comes from the support; checked in test_scene_object_supports
                if params["item"] in ("pillow", "folded"):
                    for got, want in zip(ext, size):
                        self.assertAlmostEqual(got / want, 1, delta=0.1)
                    self.assertGreater(v[:, 2].min(), -0.001)  # rests on its support plane z = 0
                else:  # a sheet keeps its area (no stretch) and its width across the support or rail
                    area = sum(g.area for g in geoms)
                    self.assertAlmostEqual(area / (size[0] * size[1]), 1, delta=0.1)
                if params["item"] == "hung":
                    self.assertAlmostEqual(ext[0] / size[0], 1, delta=0.1)
                    turn = np.pi * self.results[name]["report"]["turn_radius"] / 2  # half the turn over the rail
                    longer = max(params.get("front", 0.5), 1 - params.get("front", 0.5)) * size[1] - turn
                    self.assertAlmostEqual(-v[:, 2].min() / longer, 1, delta=0.1)

    def test_no_penetration_into_the_support(self):
        for name, params in CASES.items():
            with self.subTest(name):
                v, _, _, _ = zup(self.results[name]["glb"])
                if name in ON_OBJECT:
                    self.assertLessEqual(support_depth(v, self.results[name]["folder"]), 0.001)
                elif params["item"] == "drape" and "box" in params["support"]:
                    box = params["support"]["box"]
                    bevel = self.results[name]["report"]["place"]["support"]["bevel"]
                    self.assertLessEqual(box_depth(v, box, bevel), 0.001)
                    self.assertGreater(v[:, 2].min(), -0.001)  # nor into the floor
                    top = v[v[:, 2] > box[2] - 0.01]  # the sheet covers the support top
                    self.assertTrue((np.ptp(top[:, :2], 0) >= np.asarray(box[:2]) * 0.9).all())
                    overhang = (min(params["size"]) - max(box[:2])) / 2  # and hangs over its edges, even when small
                    self.assertLess(v[:, 2].min(), box[2] - min(0.6 * overhang, 0.9 * box[2]))
                elif params["item"] == "drape":  # the OBJ support: both objects, raised, off the origin
                    self.assertLessEqual(support_depth(v, self.results[name]["folder"]), 0.001)
                    lo, hi = np.min([b[1] for b in TABLE], 0), np.max([b[2] for b in TABLE], 0)
                    centre = (v.min(0) + v.max(0)) / 2
                    self.assertLess(np.linalg.norm(centre[:2] - (lo[:2] + hi[:2]) / 2), 0.03)  # centred on the mesh
                    self.assertLess(v[:, 2].min(), TABLE[0][1][2] - 0.08)  # hangs below the table top (floor at 0)
                elif params["item"] == "hung":
                    radius = params.get("rail_radius", 0.012)
                    self.assertGreater(np.linalg.norm(v[:, 1:], axis=1).min(), radius - 0.001)

    def test_scene_object_supports(self):
        """Placed at the support object's pose (softgoods.json place), the sheet lies on the chosen part in the world."""
        for name in sorted(ON_OBJECT):
            with self.subTest(name):
                params, r = CASES[name], self.results[name]
                spec = params.get("support") or params["rail"]
                place = r["report"]["place"]
                self.assertEqual((place["object"], place["position"]), (spec["object"], POSES[spec["object"]][0]))
                self.assertEqual(place["support"]["part"], spec["part"])
                info = json.loads((r["folder"] / "support.json").read_text())
                part, = [g for g in info["geoms"] if g["name"] == spec["part"] and g["object"] == spec["object"]]
                self.assertNotIn("cover", [g["name"] for g in info["geoms"]])  # visual-only geoms do not collide
                v = to_world(zup(r["glb"])[0], spec["object"])
                centre = to_world(np.asarray(part["pos"])[None], spec["object"])[0]
                top = part["max"][2]
                neighbours = [n["object"] for n in place["support"]["neighbours"]]
                if name == "drape_sofa_back":  # the cushion on the seat collides too (support_depth checks it)
                    self.assertIn("cushion", neighbours)
                    self.assertIn("cushion/pad", [g["object"] + "/" + g["name"] for g in info["geoms"]])
                if name in ("drape_sofa_back", "drape_desk_shelf"):  # a tall neighbour 5 cm away does not lift the
                    self.assertIn("wall" if name == "drape_sofa_back" else "shelf", neighbours)  # drop height; the
                    self.assertIn("folded_short_m", r["report"])  # side towards it starts folded down
                if params["item"] == "drape":
                    self.assertGreater(v[:, 2].min(), -0.001)  # nor into the floor
                    near = v[np.linalg.norm(v[:, :2] - centre[:2], axis=1) < 0.02]  # the sheet right above the part
                    self.assertTrue(len(near))
                    self.assertTrue(top - 0.005 < near[:, 2].min() < top + 0.03, (top, near[:, 2].min()))
                else:
                    axis = to_world(np.asarray(part["xmat"])[:, 2][None], spec["object"])[0] - to_world(np.zeros((1, 3)), spec["object"])[0]
                    rel = v - centre
                    along = rel @ axis
                    radial = np.linalg.norm(rel - along[:, None] * axis, axis=1)
                    self.assertGreater(radial.min(), part["size"][0] - 0.001)  # out of the rail
                    self.assertAlmostEqual(abs(along.mean()), params["offset"][0], delta=0.02)  # slid along it
                    self.assertAlmostEqual(np.ptp(along), params["size"][0], delta=0.04)
                    self.assertLess(v[:, 2].min(), centre[2] - 0.1)  # hangs down from it

    def test_sim_surface_and_folded_uvs(self):
        r = self.results["hung"]
        lines = (r["folder"] / "sim_surface.obj").read_text().splitlines()
        self.assertEqual(sum(line.startswith("v ") for line in lines), r["report"]["verts"])
        self.assertLessEqual(r["report"]["verts"], 2500)  # the FBA live-cloth cap
        for name in ("folded", "rag", "folded_large"):
            with self.subTest(name):
                v, _, _, geoms = zup(self.results[name]["glb"])
                w = CASES[name]["size"][0]
                for x in (-0.4 * w, 0.4 * w):  # as wide at the fold end as at the open end
                    band = v[np.abs(v[:, 0] - x) < 0.05 * w]
                    self.assertAlmostEqual(np.ptp(band[:, 1]) / CASES[name]["size"][1], 1, delta=0.05)
                g = geoms[0]  # flat top: one texel scale (UV area / area), UV u along +x
                n, area = g.face_normals, g.area_faces
                top = (n[:, 1] > 0.999) & (area > 0)  # glTF Y up
                uv = g.visual.uv[g.faces[top]]
                e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
                uv_area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
                ratio = uv_area / area[top]
                self.assertLess(ratio.max() / ratio.min(), 1.3)
                x = g.vertices[g.faces[top]][:, :, 0].ravel()
                self.assertGreater(np.corrcoef(x, uv[:, :, 0].ravel())[0, 1], 0.99)  # u runs along +x, not rotated
                uv = g.visual.uv[g.faces]  # no face is mirrored: every UV triangle winds the same way
                e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
                signed = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
                self.assertEqual(len(set(np.sign(signed[np.abs(signed) > 1e-12]))), 1)

    def test_refusals(self):
        """A sheet too coarse for its rail and a drape that does not come to rest fail with a message and no GLB."""
        cases = {"too_big": (dict(item="hung", size=[2.0, 3.0], fabric="terry"), "chords would cut through"),
                 "off_support": (dict(item="drape", size=[0.5, 0.5], fabric="jersey", support=dict(box=[0.3, 0.3, 0.4]),
                                      offset=[0.3, 0.0, 0.0], frames=1, rest_frames=0), "not at rest"),
                 "slid_off": (dict(item="drape", size=[0.5, 0.5], fabric="jersey", support=dict(box=[0.3, 0.3, 0.4]),
                                   offset=[0.35, 0.0, 0.0], frames=300), "ended beside the support")}
        for name, (params, message) in cases.items():
            with self.subTest(name):
                result = launch(self.root / f"refuse_{name}", params)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stdout + result.stderr)
                self.assertFalse((self.root / f"refuse_{name}/asset.glb").exists())

    def test_export_packs_and_rigid_items_hold_a_drop(self):
        """Through ars.world.assets.build.blender (the agent's path, into a nested new folder): the copy with edited PARAMS
        packs with provenance; pillows and folded items are rigid hulls a ball rests on, drapes and hung items are
        visual-only. The pillow takes a texture by a workspace-relative path, tiled every 0.1 m."""
        source = SCRIPT.read_text(encoding="utf-8")
        os.environ.setdefault("ARS_PYTHON", sys.executable)  # the agent shell sets it
        textured = dict(CASES["pillow"], texture="art/checker.png", texture_tile=0.1)
        for name, params, collision, free in (("pillow", textured, "hull", True), ("rag", CASES["rag"], "hull", True),
                                              ("drape", CASES["drape"], "none", False),
                                              ("hung", CASES["hung"], "none", False),
                                              ("drape_sofa_arm", dict(CASES["drape_sofa_arm"], scene="scene.json"),
                                               "none", False)):
            with self.subTest(name), tempfile.TemporaryDirectory(dir=self.root) as tmp:  # a workspace in the scene
                root = Path(tmp)
                png(root / "art/checker.png")
                edited = source.replace("P = PARAMS\n", f"PARAMS.update({params!r})\nP = PARAMS\n", 1)
                self.assertNotEqual(edited, source)
                (root / "softgoods.py").write_text(edited, encoding="utf-8")
                record = blender.export(root, "softgoods.py", "export/item")
                out = root / "export/item"
                report = json.loads((out / "softgoods.json").read_text())
                if name in ON_OBJECT:  # the support it collided with stays next to the script copy
                    self.assertTrue((out / "support.obj").is_file() and (out / "model.py").is_file())
                if "texture" in params:
                    g, = trimesh.load(out / "asset.glb", force="scene").dump()
                    self.assertIsNotNone(g.visual.material.baseColorTexture)
                    self.assertAlmostEqual(np.ptp(g.visual.uv[:, 0]), params["size"][0] / 0.1, delta=0.5)
                spec = {"kind": "import", "dir": out, "collision": collision, "free": free}
                if collision == "hull":  # a visual-only item has no collider to carry a mass
                    spec["mass"] = report["mass_kg"]
                result = pack.build(root / "packed", name, spec)
                check = contract.check(root / "packed", result["entry"], pack=result["pack"])
                self.assertTrue(check["ok"], check)
                evidence = json.loads((root / f"packed/evidence/{name}.json").read_text())["asset_source"]
                self.assertEqual(evidence["blender_version"], record["blender_version"])
                if collision == "hull":
                    self.assertLess(report["mass_kg"], 1.0)  # a pillow or a rag, not 8 kg of default density
                    top = params["size"][2] if len(params["size"]) > 2 else 0.04
                    row, = drop_probe.probe(root / "packed" / result["entry"], 0.02, [[0, 0, top + 0.2, top]])
                    print(name, "drop probe", row)
                    self.assertLess(abs(row["bottom_minus_inner_z"]), 0.01)
                    self.assertLess(row["speed_m_s"], 0.05)


if __name__ == "__main__":
    unittest.main()
