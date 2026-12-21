"""Soft-goods templates for Blender 4.5: pillow or cushion, folded towel or rag, blanket draped on a support, towel
hung on a rail. Copy this file into the workspace, edit PARAMS, then run
    python -m ars.world.assets.build.blender softgoods.py <new export dir>
and add the result with ars_asset_check / ars_scene_add_object {"kind": "import", "dir": "<export dir>", ...}.
Pillows and folded items are plain geometry (no simulation); drapes and hung items are settled with Blender cloth.
Frame: Z up, metres. GLB origin: pillow and folded = bottom centre; drape = bottom centre of the support box, or the
support mesh's own origin; hung = rail axis at the towel's mid-width. Place the object at that point in the scene.
A drape or hung item on a scene object ({"object": name}) is baked in that object's frame: add it with the support
object's position and quaternion (softgoods.json "place"). The support's collision geometry, and that of other scene
objects within the sheet's reach, is read from the scene (nearest scene.json above the run folder, or PARAMS "scene")
with $ARS_PYTHON and written next to the script as support.obj + support.json (object, part, pack_sha256, scene
commit, neighbours, sha256).
Next to asset.glb the run writes softgoods.json (params, size, mass_kg for the import spec, bake drift and timing) and,
for drape/hung with "sim_surface", sim_surface.obj (the mid-surface for ars_scene_set_deformables mesh cloth). A drape
or hung item that does not come to rest writes softgoods.json with "error" and no GLB.
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import bmesh
import bpy
from mathutils import Vector
import numpy as np

PARAMS = {
    "item": "pillow",            # pillow | folded | drape | hung
    "size": [0.45, 0.45, 0.14],  # pillow [w, d, loft]; folded [w, d] (+ optional height); drape and hung sheet [w, l]
    "fabric": "woven_cotton",    # key of FABRICS below
    "color": [0.55, 0.55, 0.55],  # linear RGB base colour
    "texture": None,             # optional image (e.g. a video-frame crop): absolute path, or relative to the run folder
    "texture_tile": None,        # metres per texture repeat; None stretches the image once over each panel/sheet
    "seed": 0,
    # pillow: seam pinch, edge sharpness (higher = boxier seat cushion), share of the loft above the seam
    "pinch": 0.08, "edge": 2.6, "top_share": 0.6,
    # folded: number of layers seen on the open sides
    "layers": 4,
    # drape support: {"box": [x, y, z]}, {"mesh": "<obj in the workspace>"} (Z up), or a scene object
    # {"object": "grey_sofa", "part": "back*"} (part: optional geom or body name glob the sheet is centred over; the
    # whole object collides). offset [dx, dy, yaw] from the support (part) centre; drop above the support's own highest
    # point under the sheet (neighbours collide but do not count; a side that would run into one starts folded down)
    "support": {"box": [0.9, 0.6, 0.45]}, "offset": [0.0, 0.0, 0.0], "drop": 0.08,
    # hung: rail None = a cylinder of rail_radius along x; or a scene object's rail geom {"object": "drying_rack",
    # "part": "rod5"} (cylinder, capsule or box; offset[0] slides along it); share of the length on the front side
    "rail": None, "rail_radius": 0.012, "front": 0.5,
    "scene": None,               # scene.json for {"object": ...}; None = the nearest scene.json above the run folder
    # bake until no vertex has moved more than rest_mm per frame on average over rest_frames frames, at most `frames`
    # frames (not at rest = no GLB; softgoods.json says why). sim_surface: also write sim_surface.obj (drape, hung)
    "frames": 900, "rest_mm": 0.1, "rest_frames": 20, "sim_surface": False,
}

# ARS FABRICS (areal density kg/m^2, thickness m; ars.front.agent_terminal.tools.cloth) and Blender cloth settings
# (tension, bending in Blender units). Blender cloth is not parameterised in SI units: a vertex mass only counts relative
# to the spring stiffness, while collision response and air drag are absolute. The vertex mass is the areal density
# times the area per vertex times BLENDER_MASS_SCALE, which puts a CELL0 vertex at 0.1-0.4 kg, the range of Blender's
# cloth presets; lighter vertices (the earlier scale of 250) never came to rest against colliders (1-9 mm jitter per
# frame). Stiffness was then tuned at CELL0 so the sheets settle on a box, a rail and a sofa within 60 s.
FABRICS = {
    "terry":        dict(areal=0.475, thickness=0.0045,  tension=75.0, bending=10.0),
    "microfiber":   dict(areal=0.275, thickness=0.00225, tension=75.0, bending=2.5),
    "jersey":       dict(areal=0.17,  thickness=0.00085, tension=25.0, bending=0.25),
    "fleece":       dict(areal=0.325, thickness=0.00225, tension=75.0, bending=5.0),
    "woven_cotton": dict(areal=0.175, thickness=0.00055, tension=75.0, bending=2.5),
}
BLENDER_MASS_SCALE = 1250.0
FILL_DENSITY = 25.0  # kg/m^3, polyester fibre fill
# Blender's cloth friction (0-80) holds far less than its name says: a fleece throw 0.1 m off centre on a box slid
# 593 mm off it at 12 and held (25 mm) at 80, so every support uses the maximum.
FRICTION = 80.0
MAX_VERTS = 2400  # one sheet stays under 5k triangles and under the FBA live-cloth particle cap
MIN_CELL, CELL0 = 0.016, 0.025  # finest cell (m; finer only for a thin rail); cell the FABRICS were tuned at

# Run by $ARS_PYTHON (Blender's Python has no MuJoCo): one scene object's collision geoms in its own frame, compiled
# from its committed pack as the checks do, written as support.obj (one "o <object>/<geom>" per geom) and support.json.
RESOLVE = r'''
import fnmatch, hashlib, json, subprocess, sys
from pathlib import Path
import mujoco
import numpy as np
from ars.agent_workflows_verified.checks.model import load_spec
from ars.base.contracts.scene.config import implicit_ground_height
from ars.base.contracts.scene.repo import resolve_reference
from ars.world.assets.mjcf.surface import geom_world_mesh, is_collision
scene_json, name, part, out, reach = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), float(sys.argv[5])
scene = json.loads(scene_json.read_text(encoding="utf-8"))
item = next((o for o in scene.get("objects", []) if o["name"] == name), None)
if item is None:
    sys.exit(f"no object {name!r} in {scene_json}: {sorted(o['name'] for o in scene.get('objects', []))}")
root = scene_json.parent


def colliders(entry):
    """Collision geoms of one scene object, compiled from its pack as the checks do, in that object's own frame."""
    manifest = json.loads(resolve_reference(root, entry["pack"]).read_text(encoding="utf-8"))
    m = load_spec(resolve_reference(root, entry["source_root"]) / manifest["entry"]).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for g in range(m.ngeom):
        mesh = geom_world_mesh(m, d, g) if is_collision(m, g) else None
        if mesh is not None:
            yield g, m, d, mesh


def pose(entry):
    x, y, z, w = (float(c) for c in entry["quaternion"])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, np.asarray(entry["position"], float)


lines, geoms, base = [], [], 1


def add(label, v, f, info):
    global base
    lines.extend([f"o {label}"] + [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v])
    lines.extend(f"f {a + base} {b + base} {c + base}" for a, b, c in f)
    base += len(v)
    geoms.append(dict(info, min=v.min(0).tolist(), max=v.max(0).tolist()))


for g, m, d, (v, f) in colliders(item):
    gname, body = m.geom(g).name or f"geom{g}", m.body(m.geom_bodyid[g]).name
    add(f"{name}/{gname}", v, f, dict(object=name, name=gname, body=body,
                          part=not part or fnmatch.fnmatch(gname, part) or fnmatch.fnmatch(body, part),
                          type=mujoco.mjtGeom(int(m.geom_type[g])).name[7:].lower(), size=m.geom_size[g].tolist(),
                          pos=d.geom_xpos[g].tolist(), xmat=d.geom_xmat[g].reshape(3, 3).tolist()))
if not any(g["part"] for g in geoms):
    sys.exit(f"{name}: no collision geom or body matches part {part!r}: {[(g['body'], g['name']) for g in geoms]}")
# other scene objects within `reach` of the part (in x and y, below its top + reach) collide too, in this frame
chosen = [g for g in geoms if g["part"]]
lo = np.min([g["min"] for g in chosen], 0) - reach
hi = np.max([g["max"] for g in chosen], 0) + reach
R0, t0 = pose(item)
neighbours, skipped = [], []
for other in scene.get("objects", []):
    if other is item or not other.get("pack"):
        continue
    R, t = pose(other)
    try:
        found = False
        for g, m, d, (v, f) in colliders(other):
            local = (v @ R.T + t - t0) @ R0
            if np.all(local.max(0)[:2] >= lo[:2]) and np.all(local.min(0)[:2] <= hi[:2]) and local.min(0)[2] <= hi[2]:
                gname = m.geom(g).name or f"geom{g}"
                add(f"{other['name']}/{gname}", local, f, dict(object=other["name"], name=gname, part=False))
                found = True
        if found:
            neighbours.append(dict(object=other["name"], pack_sha256=other.get("pack_sha256")))
    except Exception as exc:  # a neighbour that does not compile is left out and named in support.json
        skipped.append(dict(object=other["name"], reason=f"{type(exc).__name__}: {exc}"[:200]))
text = "\n".join(lines) + "\n"
(out / "support.obj").write_text(text, encoding="utf-8")
x, y, z, w = (float(c) for c in item["quaternion"])
upright = abs(1 - 2 * (x * x + y * y)) > 0.999
ground = implicit_ground_height(scene)
try:
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
except OSError:
    commit = ""
(out / "support.json").write_text(json.dumps(dict(
    schema="ars.softgoods-support.v1", object=name, part=part or None, pack_sha256=item.get("pack_sha256"),
    scene_commit=commit or None, position=item["position"], quaternion=item["quaternion"],
    ground_z=(ground or 0.0) - float(item["position"][2]) if upright else None,
    obj_sha256=hashlib.sha256(text.encode()).hexdigest(), neighbours=neighbours, skipped=skipped, geoms=geoms),
    indent=1), encoding="utf-8")
'''

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "asset.glb")
if len(argv) > 1:  # tests and batch runs: a JSON file overriding PARAMS
    with open(argv[1], encoding="utf-8") as stream:
        PARAMS.update(json.load(stream))
P = PARAMS
FAB = FABRICS[P["fabric"]]
RNG = np.random.default_rng(P["seed"])


def grid(nu, nv):
    """(nu+1)(nv+1) grid: parameters u, v in [0, 1] and quads (Blender cloth wants quads: structural + shear springs)."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    idx = np.arange(u.size).reshape(u.shape)
    return u.ravel(), v.ravel(), np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)


def mesh_object(name, verts, faces, uvs):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    me.update()
    loops = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loops)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[loops].ravel())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def material(obj):
    mat = bpy.data.materials.new(P["item"] + "_" + P["fabric"])
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = [*P["color"], 1.0]
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Sheen Weight"].default_value = 0.4
    if P["texture"]:
        image = nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(local_path(P["texture"]))
        links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)


def tile(uv, extent):
    """Panel UVs in [0, 1] (texture stretched once) or in texture repeats when texture_tile is set."""
    return uv * (np.asarray(extent) / P["texture_tile"]) if P["texture_tile"] else uv


def pillow():
    """Two panels sewn at a pinched seam: the filling pulls the middle of each edge in and rounds the faces."""
    w, d, loft = P["size"]
    n = 34
    u, v, quad = grid(n, n)
    s, t = 2 * u - 1, 2 * v - 1
    x = w / 2 * s * (1 - P["pinch"] * (1 - t ** 2))
    y = d / 2 * t * (1 - P["pinch"] * (1 - s ** 2))
    h = ((1 - np.abs(s) ** P["edge"]) * (1 - np.abs(t) ** P["edge"])) ** 0.55
    wrinkle = 1 + 0.04 * h * (1 - h) * np.sin(9 * np.arctan2(t, s) + RNG.uniform(0, 6.3))
    verts, faces, uvs = [], [], []
    for k, (side, share) in enumerate(((1, P["top_share"]), (-1, 1 - P["top_share"]))):
        verts.append(np.stack([x, y, side * loft * share * h * wrinkle], 1))
        faces.append((quad if side > 0 else quad[:, ::-1]) + k * u.size)
        uvs.append(tile(np.stack([u, v], 1), (w, d)))
    verts = np.concatenate(verts)
    verts[:, 2] -= verts[:, 2].min()
    obj = mesh_object("pillow", verts, np.concatenate(faces), np.concatenate(uvs))
    weld(obj)
    return obj, None


def folded():
    """A folded towel or rag: a slab with flat top and bottom, one round folded edge (+x, radius = half the height) and
    the layer edges showing as grooves on the three open sides. Each face keeps a straight UV grid in metres (u, v along
    its own axes, read from outside): texture_tile repeats evenly; without it the top shows the image once and the sides
    continue it at the same scale."""
    w, d = P["size"][:2]
    n_layers = int(P["layers"])
    h = P["size"][2] if len(P["size"]) > 2 else n_layers * FAB["thickness"] * 2.0
    hw, hd, hz = w / 2, d / 2, h / 2
    r_fold = min(hz, hw / 2)
    r_open = min(r_fold, max(0.002, hz / n_layers))

    def corner(a, b):  # the unit square corner onto the quarter disc (axes kept, outer edges onto the arc)
        return a * np.sqrt(1 - b * b / 2), b * np.sqrt(1 - a * a / 2)

    cells = [16, 16, min(30, max(12, 6 * n_layers))]  # per axis, so shared edges match; 30 keeps it under 5k triangles
    # outward normal, u axis, v axis (u x v = normal); every face read from outside, v up on the sides
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1))]
    half, scale = np.array([hw, hd, hz]), np.array([w, d, d])
    pts, quads, uvs, base = [], [], [], 0
    for n, t, b in faces:
        n, t, b = (np.array(x, float) for x in (n, t, b))
        ta, ba = int(np.argmax(np.abs(t))), int(np.argmax(np.abs(b)))
        u, v, quad = grid(cells[ta], cells[ba])
        s, q = (0.5 * g + 0.5 * np.sin(np.pi / 2 * g) for g in (2 * u - 1, 2 * v - 1))  # denser at the edges
        pts.append((n + s[:, None] * t + q[:, None] * b) * half)
        quads.append(quad + base)
        base += u.size
        metric = np.stack([s * half[ta], q * half[ba]], 1)  # metres along u and v (never mirrored)
        uvs.append(metric / P["texture_tile"] if P["texture_tile"] else metric / scale[[ta, ba]] + 0.5)
    p = np.concatenate(pts)
    x, y, z = p.T.copy()
    # 1. x-z profile: round fold at +x, small radius at -x (square corners onto quarter discs)
    r = np.where(x > 0, r_fold, r_open)
    a, c = (np.abs(x) - (hw - r)) / r, (np.abs(z) - (hz - r)) / r
    zone = (a > 0) & (c > 0)
    a2, c2 = corner(np.clip(a, 0, 1), np.clip(c, 0, 1))
    x = np.where(zone, np.sign(x) * (hw - r + a2 * r), x)
    z = np.where(zone, np.sign(z) * (hz - r + c2 * r), z)
    # distance inside that profile (e <= 0) and its outward normal
    qx, qz = np.abs(x) - (hw - r), np.abs(z) - (hz - r)
    out = (qx > 0) & (qz > 0)
    length = np.maximum(np.hypot(qx, qz), 1e-12)
    e = np.where(out, length, np.maximum(qx, qz)) - r
    nx = np.where(out, qx / length, (qx >= qz).astype(float)) * np.sign(x)
    nz = np.where(out, qz / length, (qx < qz).astype(float)) * np.sign(z)
    # 2. round the edges along y (the profile's boundary against the +-y sides) with r_open
    a, c = (np.abs(y) - (hd - r_open)) / r_open, (e + r_open) / r_open
    zone = (a > 0) & (c > 0)
    a2, c2 = corner(np.clip(a, 0, 1), np.clip(c, 0, 1))
    shift = np.where(zone, (c2 - np.clip(c, 0, 1)) * r_open, 0.0)
    y = np.where(zone, np.sign(y) * (hd - r_open + a2 * r_open), y)
    x, z = x + shift * nx, z + shift * nz
    # 3. layer grooves on the open sides (-x, +-y), fading out towards the fold
    groove = 0.5 - 0.5 * np.cos(2 * np.pi * n_layers * (z / h + 0.5))
    fold = np.clip((x - (hw - 2 * h)) / h, 0, 1)
    depth = 0.25 * h / n_layers * groove * (1 - fold * fold * (3 - 2 * fold))
    side_y = np.abs(p[:, 1]) > hd - 1e-9  # by position, so the shared vertical edges move the same on both faces
    y -= np.where(side_y, np.sign(p[:, 1]), 0) * depth
    x += np.where(p[:, 0] < -hw + 1e-9, depth, 0)
    verts = np.stack([x, y, z + hz], 1)
    obj = mesh_object("folded", verts, np.concatenate(quads), np.concatenate(uvs))
    weld(obj)
    return obj, None


def weld(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()


def collider(obj):
    obj.modifiers.new("Collision", "COLLISION")
    obj.collision.thickness_outer = 0.002
    obj.collision.cloth_friction = FRICTION


def sheet(name, w, l, shape, max_cell=None, max_verts=MAX_VERTS):
    """A w x l sheet whose rest UVs follow the flat layout; `shape` maps the flat coordinates (x across, s along) to
    the start pose. Cells are as small as MIN_CELL allows within the vertex budget; `max_cell` (a rail's diameter)
    refuses sheets too large to resolve the turn over it."""
    cell = max(math.sqrt(w * l / max_verts), min(MIN_CELL, max_cell or MIN_CELL))
    while (max(2, math.ceil(w / cell)) + 1) * (max(2, math.ceil(l / cell)) + 1) > max_verts:
        cell *= 1.01
    if max_cell and cell > max_cell:
        raise SystemExit(f"softgoods: a {w} x {l} m sheet needs {1000 * cell:.0f} mm cells under the {max_verts}-vertex "
                         f"cap, coarser than the {1000 * max_cell:.0f} mm turn over this rail (chords would cut through "
                         f"it); at most {max_verts * max_cell ** 2 * 0.9:.2f} m2 fits")
    nu, nv = max(2, math.ceil(w / cell)), max(2, math.ceil(l / cell))
    u, v, quads = grid(nu, nv)
    obj = mesh_object(name, shape(w * (u - 0.5), l * v), quads, tile(np.stack([u, v], 1), (w, l)))
    return obj, max(w / nu, l / nv)


def cloth(obj, cell):
    """Vertex mass ~ areal density x cell area; Blender springs act as stiffness / (spring length), so stiffness is
    scaled ~ cell too and a fabric behaves the same at every cell size (FABRICS were tuned at CELL0)."""
    mod = obj.modifiers.new("Cloth", "CLOTH")
    s = mod.settings
    s.quality = 8
    s.mass = FAB["areal"] * cell * cell * BLENDER_MASS_SCALE
    s.tension_stiffness = s.compression_stiffness = s.shear_stiffness = FAB["tension"] * cell / CELL0
    s.bending_stiffness = FAB["bending"] * cell / CELL0
    s.air_damping = 5.0
    c = mod.collision_settings
    c.distance_min = max(0.003, FAB["thickness"])
    c.use_self_collision = True
    c.self_distance_min = max(0.003, FAB["thickness"])
    c.self_friction = 5.0
    return mod


def settle(obj, mod):
    """Bake until no vertex has moved more than rest_mm per frame on average over the last rest_frames frames, at most
    `frames` frames. The test is on net displacement across the window: Blender's solver leaves a 0.1-1 mm per-frame
    jitter that does not decay with more frames (measured), while sliding or swinging moves vertices steadily."""
    scene, n = bpy.context.scene, max(1, int(P["rest_frames"]))
    cap = max(n + 1, int(P["frames"]))
    scene.frame_start, scene.frame_end = 1, cap
    mod.point_cache.frame_end = cap
    co = np.empty(3 * len(obj.data.vertices))
    window, steps, drift, settled = [], [], None, False
    for frame in range(1, cap + 1):
        scene.frame_set(frame)
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co", co)
        current = co.reshape(-1, 3).copy()
        start = current if frame == 1 else start
        if window:
            steps.append(float(np.linalg.norm(current - window[-1], axis=1).max()))
        window = (window + [current])[-(n + 1):]
        if len(window) > n:
            drift = float(np.linalg.norm(current - window[0], axis=1).max())
            if drift < P["rest_mm"] / 1000 * n:
                settled = True
                break
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return dict(settled=settled, frames_run=frame, drift_mm=None if drift is None else round(1000 * drift, 2),
                jitter_mm=round(1000 * max(steps[-n:]), 2),
                centre_shift_mm=round(1000 * float(np.linalg.norm((current - start).mean(0)[:2])), 1))


def local_path(path):
    """An absolute path, or one relative to the workspace: blender.export runs the script in a staging folder inside
    it, so the first folder above that holds the file wins."""
    if os.path.isabs(path):
        return path
    here = os.path.dirname(OUT)
    while True:
        if os.path.exists(os.path.join(here, path)):
            return os.path.join(here, path)
        if os.path.dirname(here) == here:
            raise SystemExit(f"softgoods: {path} not found in the run folder or any folder above it")
        here = os.path.dirname(here)


def import_obj(path):
    """Every object of a Z-up OBJ, in the file's own frame."""
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    parts = {o.name: o for o in bpy.context.selected_objects}
    bpy.context.view_layer.update()
    return parts


def bounds(objects):
    co = np.concatenate([np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices]) for o in objects])
    return co.min(0), co.max(0)


def scene_support(spec, reach):
    """Collision geometry of the scene object spec["object"] in its own frame, plus other scene objects within `reach`
    of the part, imported as colliders; written next to the script (support.obj, support.json) so the export folder
    keeps what the bake collided with."""
    folder = os.path.dirname(OUT)
    scene = P["scene"]
    if not scene:
        here = folder
        while not os.path.isfile(os.path.join(here, "scene.json")):
            if os.path.dirname(here) == here:
                raise SystemExit("softgoods: no scene.json above the run folder; set PARAMS['scene']")
            here = os.path.dirname(here)
        scene = os.path.join(here, "scene.json")
    python = os.environ.get("ARS_PYTHON")
    if not python:
        raise SystemExit("softgoods: ARS_PYTHON is unset; it reads the support object from the scene")
    run = subprocess.run([python, "-c", RESOLVE, local_path(scene), spec["object"], spec.get("part") or "", folder,
                          str(reach)],
                         capture_output=True, text=True, cwd=folder)
    if run.returncode:
        raise SystemExit(f"softgoods: support {spec} from {scene}:\n{run.stdout}{run.stderr}")
    with open(os.path.join(folder, "support.json"), encoding="utf-8") as stream:
        info = json.load(stream)
    return info, import_obj(os.path.join(folder, "support.obj"))


def first_hit(objects, origin, direction, limit):
    """Distance to the nearest outside face of `objects` along a ray, or None (a ray that starts inside an object
    and leaves it does not count)."""
    best = None
    for o in objects:
        inv = o.matrix_world.inverted()
        local = inv.to_3x3() @ Vector(direction)
        hit, location, normal, _ = o.ray_cast(inv @ Vector(origin), local, distance=limit)
        if hit and normal.dot(local) < 0:
            d = ((o.matrix_world @ location) - Vector(origin)).length
            best = d if best is None else min(best, d)
    return best


def highest_under(support, centre, yaw, w, l, default):
    """Highest point of the support itself (not its neighbours) under the w x l footprint: downward rays on an
    11 x 11 grid."""
    best, c, s = None, math.cos(yaw), math.sin(yaw)
    for a in np.linspace(-w / 2, w / 2, 11):
        for b in np.linspace(-l / 2, l / 2, 11):
            d = first_hit(support, (centre[0] + c * a - s * b, centre[1] + s * a + c * b, 50.0), (0, 0, -1), 100.0)
            if d is not None:
                best = 50.0 - d if best is None else max(best, 50.0 - d)
    return default if best is None else best


def clearance(neighbours, centre, yaw, w, l, z, margin=0.01):
    """How far the flat sheet at height z can reach from its centre towards +x, -x, +y, -y (its own axes) before a
    neighbour (a wall behind a sofa, a shelf beside a table): horizontal rays on 11 lines across each side."""
    c, s = math.cos(yaw), math.sin(yaw)
    ex, ey = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    o, limits = np.array([centre[0], centre[1], z]), []
    for axis, across, reach, width in ((ex, ey, w / 2, l), (-ex, ey, w / 2, l), (ey, ex, l / 2, w), (-ey, ex, l / 2, w)):
        hits = [first_hit(neighbours, o + t * across, axis, reach + margin)
                for t in np.linspace(-width / 2, width / 2, 11)]
        hits = [h for h in hits if h is not None]
        limits.append(min([reach] + [h - margin for h in hits]))
    return limits


def drape():
    w, l = P["size"][:2]
    support = P["support"]
    max_verts = MAX_VERTS
    dx, dy, yaw = P["offset"]
    place, others = None, {}
    if "object" in support:
        info, parts = scene_support(support, max(w, l))
        names = sorted({n["object"] for n in info["neighbours"]}, key=len, reverse=True)
        for label in list(parts):  # labels are "<object>/<geom>"; neighbours collide but do not set the drop height
            owner = next((n for n in names if label.startswith(n + "/")), None)
            if owner and not (label.startswith(info["object"] + "/") and len(info["object"]) > len(owner)):
                others[label] = (owner, parts.pop(label))
        own = [g for g in info["geoms"] if g["object"] == info["object"]]
        lo = np.min([g["min"] for g in own if g["part"]], 0)
        hi = np.max([g["max"] for g in own if g["part"]], 0)
        low = np.min([g["min"] for g in own], 0)[2] if info["ground_z"] is None else info["ground_z"]
        place = {k: info[k] for k in ("object", "position", "quaternion")}
        place["support"] = {k: info[k] for k in ("part", "pack_sha256", "scene_commit", "obj_sha256", "neighbours")}
    elif "box" in support:
        max_verts = 360
        bx, by, bz = support["box"]
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, bz / 2))
        box = bpy.context.object
        box.scale = (bx, by, bz)
        bpy.ops.object.transform_apply(scale=True)
        bevel = box.modifiers.new("Bevel", "BEVEL")
        radius = bevel.width = min(0.01, bx / 10, by / 10, bz / 10)
        bevel.segments = 3
        bpy.ops.object.modifier_apply(modifier="Bevel")
        parts, low, place = {"box": box}, 0.0, {"support": {"box": support["box"], "bevel": radius}}
        lo, hi = np.array([-bx / 2, -by / 2, 0.0]), np.array([bx / 2, by / 2, bz])
    else:  # every object of the OBJ collides; the floor is z = 0 of its frame (or its lowest point, if below)
        path = local_path(support["mesh"])
        parts = import_obj(path)
        lo, hi = bounds(parts.values())
        low = min(0.0, lo[2])
        copy = os.path.join(os.path.dirname(OUT), "support.obj")
        if not (os.path.exists(copy) and os.path.samefile(path, copy)):
            shutil.copyfile(path, copy)
        with open(path, "rb") as stream:
            place = {"support": {"mesh": support["mesh"], "obj_sha256": hashlib.sha256(stream.read()).hexdigest()}}
    neighbours = [o for _, o in others.values()]
    for o in list(parts.values()) + neighbours:
        collider(o)
    cx, cy = (lo[0] + hi[0]) / 2 + dx, (lo[1] + hi[1]) / 2 + dy
    z0 = highest_under(list(parts.values()), (cx, cy), yaw, w, l, hi[2]) + P["drop"]
    # a side that would run into a neighbour (a wall behind, a shelf beside) starts hanging straight down short of it
    xp, xn, yp, yn = clearance(neighbours, (cx, cy), yaw, w, l, z0) if neighbours else (w / 2, w / 2, l / 2, l / 2)
    bpy.ops.mesh.primitive_plane_add(size=max(4.0, 3 * max(w, l)), location=(cx, cy, low))
    floor = bpy.context.object
    collider(floor)
    c, s = math.cos(yaw), math.sin(yaw)

    def start(x, y):  # x across, y - l/2 along; past a limit the sheet folds down (along the side it passes most)
        y = y - l / 2
        over_x, over_y = np.maximum(x - xp, 0) + np.maximum(-xn - x, 0), np.maximum(y - yp, 0) + np.maximum(-yn - y, 0)
        fold_x = (over_x > 0) & (over_x >= over_y)
        fold_y = (over_y > 0) & ~fold_x
        x, y = np.where(fold_x, np.clip(x, -xn, xp), x), np.where(fold_y, np.clip(y, -yn, yp), y)
        z = z0 - np.where(fold_x, over_x, np.where(fold_y, over_y, 0.0))
        return np.stack([cx + c * x - s * y, cy + s * x + c * y, z], 1)

    obj, cell = sheet("drape", w, l, start, max_verts=max_verts)
    material(obj)
    info = settle(obj, cloth(obj, cell))
    co = np.array([v.co[:] for v in obj.data.vertices])
    if co[:, 2].max() < hi[2] - 0.02:  # nothing of it lies on the support any more
        info["off_support_mm"] = round(1000 * (hi[2] - co[:, 2].max()), 1)
    touching = set()
    for owner, o in others.values():
        a, b = bounds([o])
        if np.any(np.all((co > a - 0.01) & (co < b + 0.01), axis=1)):
            touching.add(owner)
    info["touching"] = sorted(touching)
    if (xp, xn, yp, yn) != (w / 2, w / 2, l / 2, l / 2):
        info["folded_short_m"] = [round(float(v), 3) for v in (xp, xn, yp, yn)]
    for o in list(parts.values()) + neighbours + [floor]:
        bpy.data.objects.remove(o)
    return obj, dict(info, **({"place": place} if place else {}))


def rail_frame(geom):
    """Radius and frame (columns: rail axis, front-to-back, up) of a scene rail geom in its object's frame."""
    R, half = np.asarray(geom["xmat"]), np.asarray(geom["size"])
    if geom["type"] in ("cylinder", "capsule"):
        axis, r = R[:, 2], half[0]
    elif geom["type"] == "box":
        k = int(np.argmax(half))
        axis, r = R[:, k], max(h for i, h in enumerate(half) if i != k)
    else:
        raise SystemExit(f"softgoods: rail {geom['name']} is a {geom['type']}; use a cylinder, capsule or box geom")
    axis = axis if axis[0] + 1e-9 * axis[1] >= 0 else -axis
    up = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    if np.linalg.norm(up) < 0.5:
        raise SystemExit(f"softgoods: rail {geom['name']} is not horizontal")
    up /= np.linalg.norm(up)
    return float(r), np.stack([axis, np.cross(up, axis), up], 1)


def hung():
    w, l = P["size"][:2]
    place, rails = None, []
    if P["rail"]:
        info, parts = scene_support(P["rail"], max(w, l))
        chosen = [g for g in info["geoms"] if g["part"]]
        if len(chosen) != 1:
            raise SystemExit(f"softgoods: rail part matches {[g['name'] for g in chosen]}; name one geom")
        r, frame = rail_frame(chosen[0])
        origin = np.asarray(chosen[0]["pos"]) + P["offset"][0] * frame[:, 0]
        for o in parts.values():
            collider(o)
        rails = list(parts.values())
        place = {k: info[k] for k in ("object", "position", "quaternion")}
        place["support"] = {k: info[k] for k in ("part", "pack_sha256", "scene_commit", "obj_sha256", "neighbours")}
    else:
        r, frame, origin = P["rail_radius"], np.eye(3), np.zeros(3)
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=w + 0.3, rotation=(0, math.pi / 2, 0), vertices=24)
        rails = [bpy.context.object]
        collider(rails[0])
    radius = r + max(0.003, FAB["thickness"]) + 0.001
    arc = math.pi * radius
    front = max(0.0, P["front"] * l - arc / 2)

    def over_rail(x, s):  # front leg down at -y, half-turn over the rail top, back leg down at +y
        theta = np.clip((s - front) / radius, 0, math.pi)
        y = np.where(s < front, -radius, np.where(s > front + arc, radius, -radius * np.cos(theta)))
        z = np.where(s < front, -(front - s), np.where(s > front + arc, -(s - front - arc), radius * np.sin(theta)))
        return np.stack([x, y, z], 1) @ frame.T + origin

    obj, cell = sheet("hung", w, l, over_rail, max_cell=2 * radius)
    material(obj)
    info = dict(settle(obj, cloth(obj, cell)), turn_radius=round(radius, 5))
    for o in rails:
        bpy.data.objects.remove(o)
    return obj, dict(info, **({"place": place} if place else {}))


def mass(obj):
    """Suggested import mass (kg): the fabric's areal density times its area (a folded item counts 2 sheets per
    layer), plus FILL_DENSITY times the volume for a pillow. The pack's default density would make a 0.45 m pillow
    weigh 8 kg."""
    w, d = P["size"][:2]
    if P["item"] == "pillow":
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        shell, volume = sum(f.calc_area() for f in bm.faces), bm.calc_volume()
        bm.free()
        return FAB["areal"] * shell + FILL_DENSITY * volume
    return FAB["areal"] * w * d * (2 * P["layers"] if P["item"] == "folded" else 1)


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj, info = dict(pillow=pillow, folded=folded, drape=drape, hung=hung)[P["item"]]()
    info = info or {}
    if P["item"] in ("pillow", "folded"):
        material(obj)
    folder = os.path.dirname(OUT)
    co = np.array([v.co[:] for v in obj.data.vertices])
    report = dict(schema="ars.softgoods-report.v1", params=P, verts=len(co),
                  tris=sum(len(p.vertices) - 2 for p in obj.data.polygons), bbox_min=co.min(0).round(4).tolist(),
                  bbox_max=co.max(0).round(4).tolist(), mass_kg=round(mass(obj), 3), seconds=round(time.time() - t0, 2),
                  **info)
    caught = f"; it touches the neighbour(s) {', '.join(info['touching'])}" if info.get("touching") else ""
    if "off_support_mm" in info:
        report["error"] = (f"the sheet ended beside the support, its highest point {info['off_support_mm']} mm below "
                           f"the support top{caught}; centre it over the support (offset) or use a smaller sheet")
    elif info.get("settled") is False:
        report["error"] = (f"not at rest after {info['frames_run']} frames: a vertex still moved {info['drift_mm']} mm "
                           f"over the last {P['rest_frames']} (limit {P['rest_mm'] * P['rest_frames']:.1f} mm){caught}; "
                           "check that the support holds the sheet (offset, size), or raise frames")
    with open(os.path.join(folder, "softgoods.json"), "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1)
    print("SOFTGOODS", json.dumps({k: v for k, v in report.items() if k != "params"}))
    if "error" in report:
        raise SystemExit("softgoods: " + report["error"])
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if P["sim_surface"] and P["item"] in ("drape", "hung"):
        bpy.ops.wm.obj_export(filepath=os.path.join(folder, "sim_surface.obj"), export_selected_objects=True,
                              export_materials=False, export_uv=False, forward_axis="Y", up_axis="Z")
    bpy.ops.export_scene.gltf(filepath=OUT, use_selection=True, export_format="GLB")


main()
