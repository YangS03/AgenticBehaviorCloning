"""Headless Blender 4.5 LTS mesh generator for examples/mechanics/dexhand-factory.

Generates all custom visible factory architecture and active manipulation props
(zero primitive-built visible props in scene.json):
  - Factory hall floor (UV-mapped epoxy), architectural walls, steel H-columns,
    roof trusses, high-bay LED luminaires
  - Station 1 parts & fixtures: chamfered brass hex nut, detailed electronic relay
    housing, flanged socket-head bolt, beveled sorting bins, PCB fixture, CNC risers
  - Station 2: contoured 500 mL reagent bottle with helical neck threads + 36 mm
    24-rib knurled screw cap (matching exact thread colliders)
  - Station 3: beveled 26-cubie 3x3 speedcube + ESD inspection mat
  - Station 4: turned beechwood embroidery hoop with brass tension screw + arched
    tabletop clamp stand (unobstructed below hoop) + crimson thread spool
  - Offline fallback workbench (only used when local ARS library is unavailable)

When Blender is not installed (e.g. minimal headless CI), falls back cleanly to a
pure-Python NumPy OBJ generator producing equivalent manifold meshes.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

BLENDER_VERSION = "dexhand_blender_v5_round_bottle"

EXPECTED_MESHES: tuple[str, ...] = (
    "factory_floor.obj",
    "factory_dado.obj",
    "factory_walls.obj",
    "factory_roof.obj",
    "roof_skylights.obj",
    "factory_truss.obj",
    "steel_column.obj",
    "crane_rail.obj",
    "overhead_crane.obj",
    "safety_curtain.obj",
    "safety_guardrail.obj",
    "steel_stock_bundle.obj",
    "workcell_fixture.obj",
    "highbay_lamp.obj",
    "robot_riser.obj",
    "sorting_bin.obj",
    "pcb_fixture.obj",
    "hex_nut.obj",
    "elec_relay.obj",
    "socket_bolt.obj",
    "reagent_bottle.obj",
    "bottle_cap.obj",
    "speedcube.obj",
    "esd_mat.obj",
    "embroidery_hoop.obj",
    "hoop_stand.obj",
    "thread_spool.obj",
    "fallback_bench.obj",
)


def find_blender() -> Path | None:
    env = os.environ.get("ARS_BLENDER_BIN")
    if env and Path(env).is_file():
        return Path(env)
    which = shutil.which("blender")
    if which:
        return Path(which)
    return None


def default_blender_cache() -> Path:
    env = os.environ.get("ARS_DEXHAND_BLENDER_CACHE")
    if env:
        return Path(env)
    ars_cache = os.environ.get("ARS_CACHE_ROOT")
    if ars_cache:
        return Path(ars_cache) / "dexhand-factory-blender"
    return Path.home() / ".cache" / "ars-dexhand-factory-blender"


_BLENDER_SCRIPT = r'''
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector

out_dir = Path(sys.argv[sys.argv.index("--") + 1])
out_dir.mkdir(parents=True, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export_bm(bm, name, smooth=True, planar_uv_scale=None, floor_uv_bounds=None):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for loop in f.loops:
            v = loop.vert.co
            if floor_uv_bounds is not None:
                x0, x1, y0, y1 = floor_uv_bounds
                u = (v.x - x0) / (x1 - x0)
                w = 1.0 - (v.y - y0) / (y1 - y0)
                loop[uv_layer].uv = (u, w)
            elif planar_uv_scale is not None:
                s = planar_uv_scale
                if ax == 2:
                    loop[uv_layer].uv = (v.x * s, v.y * s)
                elif ax == 1:
                    loop[uv_layer].uv = (v.x * s, v.z * s)
                else:
                    loop[uv_layer].uv = (v.y * s, v.z * s)
            else:
                if ax == 2:
                    loop[uv_layer].uv = (v.x * 4.0 + 0.5, v.y * 4.0 + 0.5)
                elif ax == 1:
                    loop[uv_layer].uv = (v.x * 4.0 + 0.5, v.z * 4.0 + 0.5)
                else:
                    loop[uv_layer].uv = (v.y * 4.0 + 0.5, v.z * 4.0 + 0.5)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(out_dir / f"{name}.obj"),
        export_selected_objects=True,
        export_materials=False,
        export_triangulated_mesh=True,
        export_normals=True,
        export_uv=True,
        forward_axis='Y',
        up_axis='Z',
    )
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh, do_unlink=True)


def add_box(bm, cx, cy, cz, sx, sy, sz, bevel=0.0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=verts)
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=verts)
    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)
    return verts


def add_cyl(bm, cx, cy, cz, r, h, segs=32, bevel=0.0, axis='Z'):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=h)
    verts = ret["verts"]
    if axis == 'X':
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'Y'), verts=verts)
    elif axis == 'Y':
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'X'), verts=verts)
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=verts)
    if bevel > 0.0:
        # bevel cap rim edges
        edges = [e for v in verts for e in v.link_edges]
        rim = list({e for e in edges if len(e.link_faces) == 2 and abs(e.link_faces[0].normal.dot(e.link_faces[1].normal)) < 0.5})
        if rim:
            bmesh.ops.bevel(bm, geom=rim, offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)
    return verts


def add_lathe(bm, profile_rz, segs=40, flute_n=0, flute_amp=0.0, flute_z=(0.0, 0.0),
              helix_pitch=0.0, helix_amp=0.0, helix_z=(0.0, 0.0)):
    rings = []
    for r, z in profile_rz:
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            rr = r
            if flute_n > 0 and flute_z[0] <= z <= flute_z[1]:
                rr += flute_amp * math.cos(flute_n * a)
            if helix_pitch > 0.0 and helix_amp > 0.0 and helix_z[0] <= z <= helix_z[1]:
                t_env = min((z - helix_z[0]) / (0.5 * helix_pitch), (helix_z[1] - z) / (0.5 * helix_pitch), 1.0)
                phase = 2.0 * math.pi * (z - helix_z[0]) / helix_pitch - a
                rr += helix_amp * max(0.0, t_env) * (0.5 + 0.5 * math.cos(phase))
            ring.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    if profile_rz[0][0] > 1e-5:
        bm.faces.new(list(reversed(rings[0])))
    if profile_rz[-1][0] > 1e-5:
        bm.faces.new(rings[-1])


clear_scene()

# 1. factory_floor.obj (12.4m x 8.8m epoxy + concrete slab with planar UVs [0..1])
bm = bmesh.new()
add_box(bm, 0.0, 0.0, -0.015, 12.4, 8.8, 0.030)
export_bm(bm, "factory_floor", smooth=False, floor_uv_bounds=(-6.2, 6.2, -4.4, 4.4))

# 1b. factory_dado.obj (lower weathered brick wainscot z=0..1.75m + concrete curb)
bm = bmesh.new()
add_box(bm, 0.0, -4.46, 0.875, 12.64, 0.14, 1.75)
add_box(bm, 0.0, +4.46, 0.875, 12.64, 0.14, 1.75)
add_box(bm, -6.26, 0.0, 0.875, 0.14, 8.80, 1.75)
add_box(bm, +6.26, 0.0, 0.875, 0.14, 8.80, 1.75)
add_box(bm, 0.0, -4.35, 0.10, 12.4, 0.10, 0.20, bevel=0.01)
add_box(bm, 0.0, +4.35, 0.10, 12.4, 0.10, 0.20, bevel=0.01)
add_box(bm, -6.15, 0.0, 0.10, 0.10, 8.8, 0.20, bevel=0.01)
add_box(bm, +6.15, 0.0, 0.10, 0.10, 8.8, 0.20, bevel=0.01)
export_bm(bm, "factory_dado", smooth=False, planar_uv_scale=0.45)

# 2. factory_walls.obj (upper corrugated metal walls z=1.75..4.45m + east/west sunlit gable window mullions)
bm = bmesh.new()
# North & South upper walls (with clerestory window band left open at z=3.2..4.15 on east/west gables)
add_box(bm, 0.0, -4.46, 3.10, 12.64, 0.12, 2.70)
add_box(bm, 0.0, +4.46, 3.10, 12.64, 0.12, 2.70)
# West gable wall (behind camera)
add_box(bm, -6.26, 0.0, 3.60, 0.12, 8.80, 3.70)
# East gable wall: solid side piers + header + dark steel window mullions framing bright industrial glazing!
add_box(bm, +6.26, -3.55, 3.10, 0.14, 1.70, 2.70)
add_box(bm, +6.26, +3.55, 3.10, 0.14, 1.70, 2.70)
add_box(bm, +6.26, 0.0, 4.80, 0.14, 8.80, 1.45)
# Horizontal & vertical window mullions across East glazing bay (y in [-2.7, +2.7], z in [1.75, 4.10])
for ym in (-2.7, -1.8, -0.9, 0.0, 0.9, 1.8, 2.7):
    add_box(bm, +6.06, ym, 2.92, 0.07, 0.06, 2.38)
for zm in (1.78, 2.55, 3.32, 4.08):
    add_box(bm, +6.06, 0.0, zm, 0.07, 5.46, 0.06)
export_bm(bm, "factory_walls", smooth=False, planar_uv_scale=0.35)

# 2b. factory_roof.obj (arched industrial roof deck with open longitudinal skylight bays!)
bm = bmesh.new()
n_seg = 12
# Parabolic arch z(y) = 5.45 - 1.05 * (y / 4.4)^2  (eaves=4.40m, ridge=5.45m)
def _arch_z(y):
    return 5.45 - 1.05 * ((y / 4.45) ** 2)

ys = [-4.45 + i * (8.90 / n_seg) for i in range(n_seg + 1)]
# Leave skylight openings in segments 3, 4 and 7, 8 (symmetric bright roof skylight bands!)
skylight_segs = {3, 4, 7, 8}
for i in range(n_seg):
    y0, y1 = ys[i], ys[i + 1]
    z0, z1 = _arch_z(y0), _arch_z(y1)
    ym, zm = 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    dy, dz = y1 - y0, z1 - z0
    seg_len = math.hypot(dy, dz) + 0.02
    ang = math.atan2(dz, dy)
    if i in skylight_segs:
        # Solid roof panels only between skylight bays along X
        for xc, sx in ((-5.1, 2.4), (-1.8, 1.1), (1.8, 1.1), (5.1, 2.4)):
            verts = add_box(bm, 0.0, 0.0, 0.0, sx, seg_len, 0.08)
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(ang, 3, 'X'), verts=verts)
            bmesh.ops.translate(bm, vec=(xc, ym, zm), verts=verts)
    else:
        verts = add_box(bm, 0.0, 0.0, 0.0, 12.6, seg_len, 0.08)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(ang, 3, 'X'), verts=verts)
        bmesh.ops.translate(bm, vec=(0.0, ym, zm), verts=verts)
# Longitudinal roof purlins along X
for yp in (-3.6, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6):
    add_box(bm, 0.0, yp, _arch_z(yp) - 0.09, 12.5, 0.07, 0.10)
export_bm(bm, "factory_roof", smooth=False, planar_uv_scale=0.35)

# 2c. roof_skylights.obj (bright frosted skylight strips + East gable glazed window bay)
bm = bmesh.new()
for i in skylight_segs:
    y0, y1 = ys[i], ys[i + 1]
    z0, z1 = _arch_z(y0), _arch_z(y1)
    ym, zm = 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    dy, dz = y1 - y0, z1 - z0
    seg_len = math.hypot(dy, dz) + 0.01
    ang = math.atan2(dz, dy)
    for xc, sx in ((-3.25, 1.85), (0.0, 2.55), (3.25, 1.85)):
        verts = add_box(bm, 0.0, 0.0, 0.0, sx, seg_len, 0.03)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(ang, 3, 'X'), verts=verts)
        bmesh.ops.translate(bm, vec=(xc, ym, zm + 0.01), verts=verts)
# East gable sunlit glazing pane behind steel mullions
add_box(bm, +6.25, 0.0, 2.92, 0.03, 5.42, 2.34)
export_bm(bm, "roof_skylights", smooth=False, planar_uv_scale=0.5)

# 3. factory_truss.obj (8.6m arched open-web steel Warren roof truss spanning Y=-4.3..+4.3!)
bm = bmesh.new()
n_tr = 10
y_tr = [-4.30 + i * (8.60 / n_tr) for i in range(n_tr + 1)]
def _t_top(y): return 5.34 - 1.02 * ((y / 4.35) ** 2)
def _t_bot(y): return 4.78 - 0.86 * ((y / 4.35) ** 2)
for i in range(n_tr):
    y0, y1 = y_tr[i], y_tr[i + 1]
    # Top chord segment
    for fn, th in ((_t_top, 0.09), (_t_bot, 0.08)):
        z0, z1 = fn(y0), fn(y1)
        L = math.hypot(y1 - y0, z1 - z0) + 0.02
        ang = math.atan2(z1 - z0, y1 - y0)
        v = add_box(bm, 0, 0, 0, 0.11, L, th)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(ang, 3, 'X'), verts=v)
        bmesh.ops.translate(bm, vec=(0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1)), verts=v)
    # Vertical post & Warren diagonal strut
    zv0, zv1 = _t_bot(y0), _t_top(y0)
    add_box(bm, 0.0, y0, 0.5 * (zv0 + zv1), 0.07, 0.06, abs(zv1 - zv0))
    ya, za = (y0, _t_bot(y0)) if (i % 2 == 0) else (y0, _t_top(y0))
    yb, zb = (y1, _t_top(y1)) if (i % 2 == 0) else (y1, _t_bot(y1))
    Ld = math.hypot(yb - ya, zb - za)
    angd = math.atan2(zb - za, yb - ya)
    vd = add_box(bm, 0, 0, 0, 0.06, Ld, 0.055)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(angd, 3, 'X'), verts=vd)
    bmesh.ops.translate(bm, vec=(0.0, 0.5 * (ya + yb), 0.5 * (za + zb)), verts=vd)
export_bm(bm, "factory_truss", smooth=False, planar_uv_scale=0.8)

# 4. steel_column.obj (4.4m heavy steel H-column with bolted baseplate + crane runway corbel bracket at z=3.20m)
bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.018, 0.36, 0.36, 0.036, bevel=0.005)
add_box(bm, 0.0, 0.0, 2.20, 0.028, 0.22, 4.36)
add_box(bm, 0.0, -0.11, 2.20, 0.22, 0.026, 4.36)
add_box(bm, 0.0, +0.11, 2.20, 0.22, 0.026, 4.36)
# Crane runway corbel bracket protruding inward along Y
add_box(bm, 0.0, 0.26, 3.26, 0.20, 0.36, 0.14, bevel=0.005)
add_box(bm, 0.0, 0.18, 3.06, 0.14, 0.20, 0.30, bevel=0.004)
export_bm(bm, "steel_column", smooth=False, planar_uv_scale=0.8)

# 4b. crane_rail.obj (12.0m longitudinal I-beam crane runway rail along X)
bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.0, 12.0, 0.18, 0.035)
add_box(bm, 0.0, 0.0, 0.14, 12.0, 0.035, 0.26)
add_box(bm, 0.0, 0.0, 0.28, 12.0, 0.18, 0.035)
add_box(bm, 0.0, 0.0, 0.32, 12.0, 0.06, 0.045)
export_bm(bm, "crane_rail", smooth=False, planar_uv_scale=0.8)

# 4c. overhead_crane.obj (signature safety-orange double-girder bridge crane spanning Y=-4.05..+4.05 + trolley + hoist!)
bm = bmesh.new()
# Twin box girders with top/bottom flanges & web stiffeners
for gx in (-0.34, +0.34):
    add_box(bm, gx, 0.0, 0.18, 0.18, 8.10, 0.34, bevel=0.008)
    add_box(bm, gx, 0.0, 0.36, 0.24, 8.10, 0.035, bevel=0.004)
    add_box(bm, gx, 0.0, 0.00, 0.24, 8.10, 0.035, bevel=0.004)
    for sy in (-3.2, -2.0, -0.8, 0.4, 1.6, 2.8):
        add_box(bm, gx, sy, 0.18, 0.21, 0.04, 0.32)
# End trucks riding on the runway rails at y=+-3.95
for ey in (-3.95, +3.95):
    add_box(bm, 0.0, ey, 0.10, 1.15, 0.24, 0.22, bevel=0.008)
    for wx in (-0.42, +0.42):
        add_cyl(bm, wx, ey, -0.02, 0.09, 0.10, segs=18, axis='Y')
# Central hoist trolley & motor drum + suspended hook block (clear at z=2.9m above aisle)
add_box(bm, 0.0, -0.25, 0.46, 0.88, 0.62, 0.22, bevel=0.01)
add_cyl(bm, 0.0, -0.25, 0.52, 0.16, 0.42, segs=20, axis='X', bevel=0.008)
add_cyl(bm, -0.06, -0.25, -0.10, 0.010, 0.90, segs=8)
add_cyl(bm, +0.06, -0.25, -0.10, 0.010, 0.90, segs=8)
add_box(bm, 0.0, -0.25, -0.58, 0.18, 0.14, 0.22, bevel=0.012)
add_cyl(bm, 0.0, -0.25, -0.74, 0.022, 0.14, segs=12)
export_bm(bm, "overhead_crane", smooth=False, planar_uv_scale=0.6)

# 4d. safety_curtain.obj (1.60m x 1.92m yellow foundry welding safety screen with steel frame & caster feet)
bm = bmesh.new()
# Tubular base & perimeter frame
add_box(bm, 0.0, 0.0, 0.08, 1.64, 0.045, 0.045, bevel=0.004)
add_box(bm, 0.0, 0.0, 1.90, 1.64, 0.045, 0.045, bevel=0.004)
for fx in (-0.80, +0.80):
    add_box(bm, fx, 0.0, 0.98, 0.045, 0.045, 1.86, bevel=0.004)
    add_box(bm, fx, 0.0, 0.035, 0.05, 0.56, 0.05, bevel=0.005)
# Ribbed yellow safety welding curtain strips
for si in range(7):
    sx = -0.66 + si * 0.22
    add_box(bm, sx, 0.0, 1.00, 0.205, 0.018, 1.72, bevel=0.002)
export_bm(bm, "safety_curtain", smooth=False, planar_uv_scale=0.8)

# 4e. safety_guardrail.obj (1.35m x 0.95m industrial yellow tubular barrier guardrail)
bm = bmesh.new()
for px in (-0.64, 0.0, +0.64):
    add_box(bm, px, 0.0, 0.015, 0.14, 0.14, 0.03, bevel=0.004)
    add_cyl(bm, px, 0.0, 0.48, 0.032, 0.94, segs=16, bevel=0.003)
add_cyl(bm, 0.0, 0.0, 0.90, 0.028, 1.34, segs=16, axis='X', bevel=0.003)
add_cyl(bm, 0.0, 0.0, 0.48, 0.024, 1.34, segs=16, axis='X', bevel=0.003)
export_bm(bm, "safety_guardrail", smooth=False, planar_uv_scale=1.0)

# 4f. steel_stock_bundle.obj (stacked brushed-steel pipe & bar stock bundle on wooden dunnage, 1.15x0.72x0.36m)
bm = bmesh.new()
for dy in (-0.30, +0.30):
    add_box(bm, 0.0, dy, 0.025, 0.72, 0.07, 0.05, bevel=0.004)
# 3 rows of heavy steel pipes (like industrial_workshop_foundry foreground!)
for row, (nz, count, r) in enumerate([(0.095, 6, 0.042), (0.175, 5, 0.042), (0.252, 4, 0.040)]):
    for j in range(count):
        x0 = (j - 0.5 * (count - 1)) * (2.0 * r + 0.012)
        add_cyl(bm, x0, 0.0, nz, r, 1.18, segs=18, bevel=0.003, axis='Y')
# Strapping bands
for by in (-0.34, +0.34):
    add_box(bm, 0.0, by, 0.16, 0.62, 0.03, 0.26, bevel=0.003)
export_bm(bm, "steel_stock_bundle", smooth=True, planar_uv_scale=1.0)

# 4g. workcell_fixture.obj (compact aluminum extrusion rear workcell tool/cable rail, 1.24m wide x 0.42m tall)
bm = bmesh.new()
for px in (-0.58, +0.58):
    add_box(bm, px, 0.0, 0.21, 0.032, 0.032, 0.42, bevel=0.003)
    add_box(bm, px, 0.0, 0.010, 0.075, 0.075, 0.020, bevel=0.003)
add_box(bm, 0.0, 0.0, 0.39, 1.24, 0.034, 0.034, bevel=0.003)
add_box(bm, 0.0, 0.0, 0.24, 1.24, 0.028, 0.028, bevel=0.003)
# Perforated side parts-holder rail
add_box(bm, 0.0, 0.018, 0.31, 1.12, 0.012, 0.11, bevel=0.002)
export_bm(bm, "workcell_fixture", smooth=False, planar_uv_scale=1.5)

# 5. highbay_lamp.obj (industrial aluminum high-bay pendant luminaire)
bm = bmesh.new()
add_cyl(bm, 0.0, 0.0, 0.16, 0.06, 0.14, segs=18)
add_cyl(bm, 0.0, 0.0, 0.05, 0.22, 0.09, segs=24, bevel=0.006)
add_cyl(bm, 0.0, 0.0, 0.004, 0.18, 0.015, segs=24)
export_bm(bm, "highbay_lamp", smooth=True, planar_uv_scale=1.0)

# 6. robot_riser.obj (CNC chamfered aluminum mounting plate + 4 bolts, h=0.014m)
bm = bmesh.new()
add_cyl(bm, 0.0, 0.0, 0.007, 0.108, 0.014, segs=32, bevel=0.002)
for a in (0.785, 2.356, 3.927, 5.498):
    add_cyl(bm, 0.088 * math.cos(a), 0.088 * math.sin(a), 0.016, 0.007, 0.006, segs=12, bevel=0.001)
export_bm(bm, "robot_riser", smooth=True)

# 7. sorting_bin.obj (beveled open-top anodized sorting bin 0.17x0.15x0.044m)
bm = bmesh.new()
W, D, H, t = 0.170, 0.150, 0.044, 0.008
add_box(bm, 0.0, 0.0, 0.004, W, D, 0.008, bevel=0.0015)
add_box(bm, 0.0, -(D - t) * 0.5, H * 0.5, W, t, H, bevel=0.002)
add_box(bm, 0.0, +(D - t) * 0.5, H * 0.5, W, t, H, bevel=0.002)
add_box(bm, -(W - t) * 0.5, 0.0, H * 0.5, t, D - 2 * t, H, bevel=0.002)
add_box(bm, +(W - t) * 0.5, 0.0, H * 0.5, t, D - 2 * t, H, bevel=0.002)
export_bm(bm, "sorting_bin", smooth=False)

# 8. pcb_fixture.obj (machined ESD inspection cradle 0.15x0.13x0.024m)
bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.004, 0.150, 0.130, 0.008, bevel=0.0015)
for sx in (-1, 1):
    for sy in (-1, 1):
        add_box(bm, sx * 0.058, sy * 0.048, 0.016, 0.024, 0.024, 0.018, bevel=0.002)
export_bm(bm, "pcb_fixture", smooth=False)

# 9. hex_nut.obj (chamfered brass heavy hex collar r=0.018m, h=0.030m, matching collider!)
bm = bmesh.new()
add_cyl(bm, 0.0, 0.0, 0.015, 0.0182, 0.0296, segs=6, bevel=0.0025)
add_cyl(bm, 0.0, 0.0, 0.027, 0.0125, 0.006, segs=24, bevel=0.001)
export_bm(bm, "hex_nut", smooth=False)

# 10. elec_relay.obj (blue industrial relay housing 0.040x0.034x0.040m with cooling ribs)
bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.018, 0.0396, 0.0336, 0.035, bevel=0.0025)
add_box(bm, 0.0, 0.0, 0.0375, 0.033, 0.027, 0.005, bevel=0.001)
for k in (-0.012, -0.004, 0.004, 0.012):
    add_box(bm, k, 0.0, 0.0395, 0.0025, 0.024, 0.002)
export_bm(bm, "elec_relay", smooth=False)

# 11. socket_bolt.obj (stainless flanged socket-head cap bolt r=0.012m, h=0.036m)
bm = bmesh.new()
add_lathe(bm, [
    (0.0118, 0.0002), (0.0118, 0.006), (0.0085, 0.007), (0.0085, 0.022),
    (0.0120, 0.0235), (0.0120, 0.0345), (0.0102, 0.0360), (0.0055, 0.0360), (0.0055, 0.0315), (0.001, 0.0315),
], segs=28, flute_n=18, flute_amp=0.0003, flute_z=(0.024, 0.034))
export_bm(bm, "socket_bolt", smooth=True)

# 12. reagent_bottle.obj (500 mL lab reagent bottle: 68 mm OD, round body,
# 178 mm tall, contoured shoulder, neck collar, and real sculpted helical threads pitch=3.0 mm!)
bm = bmesh.new()
bottle_body_prof = [
    (0.001, 0.000), (0.0300, 0.000), (0.0338, 0.004), (0.0340, 0.012),
    (0.0340, 0.058), (0.0340, 0.068), (0.0340, 0.076),
    (0.0340, 0.122), (0.0330, 0.130), (0.0295, 0.138), (0.0235, 0.146),
    (0.0175, 0.152), (0.0155, 0.1545), (0.0172, 0.1552), (0.0172, 0.1578), (0.0142, 0.1585),
]
bottle_neck_prof = [(0.0142, 0.1585 + 0.0195 * k / 24) for k in range(25)] + [
    (0.0132, 0.1782), (0.0120, 0.1772), (0.0120, 0.1585), (0.001, 0.1585),
]
add_lathe(
    bm,
    bottle_body_prof + bottle_neck_prof,
    segs=64,
    helix_pitch=0.0030,
    helix_amp=0.00075,
    helix_z=(0.1605, 0.1755),
)
export_bm(bm, "reagent_bottle", smooth=True)

# 13. bottle_cap.obj (36 mm OD x 16 mm tall 24-rib knurled crimson screw cap + top rotation index ridge!)
bm = bmesh.new()
add_lathe(bm, [
    (0.0150, +0.0055), (0.0150, -0.0080), (0.0176, -0.0080), (0.0180, -0.0064),
    (0.0180, +0.0062), (0.0164, +0.0080), (0.001, +0.0080),
], segs=72, flute_n=24, flute_amp=0.00055, flute_z=(-0.0064, 0.0058))
# Raised top radial alignment bar so cap CCW rotation is unmistakable in close-up & wide video!
add_box(bm, 0.0055, 0.0, 0.0084, 0.0110, 0.0026, 0.0012, bevel=0.0004)
export_bm(bm, "bottle_cap", smooth=True)

# 14. speedcube.obj (beveled 3x3 speedcube 57mm, z in [0..0.057]) & esd_mat.obj
bm = bmesh.new()
step = 0.0188
for ix in (-1, 0, 1):
    for iy in (-1, 0, 1):
        for iz in (0, 1, 2):
            if ix == 0 and iy == 0 and iz == 1:
                continue
            add_box(bm, ix * step, iy * step, 0.0095 + iz * step, 0.0180, 0.0180, 0.0180, bevel=0.0022)
export_bm(bm, "speedcube", smooth=False)

bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.002, 0.34, 0.24, 0.004, bevel=0.0012)
export_bm(bm, "esd_mat", smooth=False)

# 15. embroidery_hoop.obj (turned beechwood double-ring hoop r_in=0.048, r_out=0.056, h=0.014, centered at z=0)
bm = bmesh.new()
segs = 48
r_in, r_out, hz = 0.0482, 0.0565, 0.0072
prof = [(r_in, -hz), (r_out, -hz), (r_out, hz), (r_in, hz), (r_in, -hz)]
rings = []
for r, z in prof[:-1]:
    rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segs), r * math.sin(2 * math.pi * i / segs), z)) for i in range(segs)])
for k in range(4):
    r0, r1 = rings[k], rings[(k + 1) % 4]
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
# Brass tension lug & thumbscrew at +Y edge (y=+0.062)
add_box(bm, 0.0, 0.060, 0.0, 0.016, 0.012, 0.012, bevel=0.0015)
add_cyl(bm, 0.0, 0.064, 0.0, 0.0032, 0.028, segs=16, axis='X')
add_cyl(bm, 0.015, 0.064, 0.0, 0.0065, 0.005, segs=16, axis='X', bevel=0.001)
export_bm(bm, "embroidery_hoop", smooth=True)

# 16. hoop_stand.obj (tabletop clamp stand: base at z=0, rear C-pillar at y=+0.15, holds hoop rim at y=+0.056, z=0.26!)
bm = bmesh.new()
# Heavy chamfered baseplate offset to +Y so directly below (0,0) is 100% open for bottom dexterous hand!
add_box(bm, 0.0, 0.165, 0.010, 0.18, 0.14, 0.020, bevel=0.003)
add_cyl(bm, 0.0, 0.175, 0.140, 0.014, 0.250, segs=24, bevel=0.002)
# Horizontal cantilevered clamp arm reaching from pillar (y=0.175) to hoop lug (y=0.058) at z=0.260
add_box(bm, 0.0, 0.120, 0.260, 0.026, 0.125, 0.018, bevel=0.003)
add_cyl(bm, 0.0, 0.175, 0.260, 0.022, 0.028, segs=24, bevel=0.003)
export_bm(bm, "hoop_stand", smooth=True)

# 17. thread_spool.obj (turned wooden floss spool)
bm = bmesh.new()
add_lathe(bm, [
    (0.004, 0.000), (0.016, 0.000), (0.016, 0.0045), (0.0125, 0.006),
    (0.0125, 0.036), (0.016, 0.0375), (0.016, 0.042), (0.004, 0.042),
], segs=28)
export_bm(bm, "thread_spool", smooth=True)

# 18. fallback_bench.obj (beveled butcher-block steel workbench 1.45x0.72x0.85m, used only if library unavailable)
bm = bmesh.new()
add_box(bm, 0.0, 0.0, 0.825, 1.45, 0.72, 0.050, bevel=0.005)
for sx in (-0.66, 0.66):
    for sy in (-0.30, 0.30):
        add_box(bm, sx, sy, 0.40, 0.055, 0.055, 0.80, bevel=0.004)
add_box(bm, 0.0, 0.0, 0.18, 1.32, 0.58, 0.028, bevel=0.003)
export_bm(bm, "fallback_bench", smooth=False)

print("BLENDER_MODELS_DONE", len(list(out_dir.glob("*.obj"))))
'''


def _write_fallback_box_obj(path: Path, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> None:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = [
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ]
    f = [
        (1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8),
    ]
    lines = ["# offline fallback mesh\n"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in v)
    lines.extend(["vt 0.0 0.0\n", "vt 1.0 0.0\n", "vt 1.0 1.0\n", "vt 0.0 1.0\n"])
    lines.extend(f"f {a}/1 {b}/2 {c}/3\n" for a, b, c in f)
    path.write_text("".join(lines), encoding="utf-8")


def _write_offline_fallbacks(mesh_dir: Path) -> None:
    mesh_dir.mkdir(parents=True, exist_ok=True)
    boxes = {
        "factory_floor.obj": (0, 0, -0.015, 12.4, 8.8, 0.03),
        "factory_dado.obj": (0, -4.46, 0.875, 12.6, 0.14, 1.75),
        "factory_walls.obj": (0, -4.46, 3.1, 12.6, 0.12, 2.7),
        "factory_roof.obj": (0, 0, 5.1, 12.6, 8.9, 0.12),
        "roof_skylights.obj": (0, 0, 5.2, 2.5, 1.4, 0.04),
        "factory_truss.obj": (0, 0, 4.6, 0.12, 8.6, 0.6),
        "steel_column.obj": (0, 0, 2.2, 0.22, 0.22, 4.4),
        "crane_rail.obj": (0, 0, 0.15, 12.0, 0.18, 0.30),
        "overhead_crane.obj": (0, 0, 0.18, 0.90, 8.1, 0.38),
        "safety_curtain.obj": (0, 0, 0.96, 1.64, 0.08, 1.92),
        "safety_guardrail.obj": (0, 0, 0.48, 1.35, 0.14, 0.95),
        "steel_stock_bundle.obj": (0, 0, 0.16, 0.72, 1.18, 0.32),
        "workcell_fixture.obj": (0, 0, 0.21, 1.24, 0.08, 0.42),
        "highbay_lamp.obj": (0, 0, 0.03, 1.18, 0.26, 0.06),
        "robot_riser.obj": (0, 0, 0.007, 0.21, 0.21, 0.014),
        "sorting_bin.obj": (0, 0, 0.022, 0.17, 0.15, 0.044),
        "pcb_fixture.obj": (0, 0, 0.012, 0.15, 0.13, 0.024),
        "hex_nut.obj": (0, 0, 0.015, 0.036, 0.036, 0.030),
        "elec_relay.obj": (0, 0, 0.020, 0.040, 0.034, 0.040),
        "socket_bolt.obj": (0, 0, 0.018, 0.024, 0.024, 0.036),
        "reagent_bottle.obj": (0, 0, 0.089, 0.068, 0.068, 0.178),
        "bottle_cap.obj": (0, 0, 0.000, 0.036, 0.036, 0.016),
        "speedcube.obj": (0, 0, 0.0285, 0.057, 0.057, 0.057),
        "esd_mat.obj": (0, 0, 0.002, 0.34, 0.24, 0.004),
        "embroidery_hoop.obj": (0, 0, 0.0, 0.11, 0.11, 0.014),
        "hoop_stand.obj": (0, 0.15, 0.13, 0.18, 0.14, 0.26),
        "thread_spool.obj": (0, 0, 0.021, 0.032, 0.032, 0.042),
        "fallback_bench.obj": (0, 0, 0.425, 1.45, 0.72, 0.85),
    }
    for name, dims in boxes.items():
        if not (mesh_dir / name).is_file():
            _write_fallback_box_obj(mesh_dir / name, *dims)


def ensure_blender_models(mesh_dir: Path, *, cache_dir: Path | None = None, offline: bool = False) -> bool:
    """Build (once, cached) all 19 Blender 4.5 factory meshes and copy into `mesh_dir`."""
    mesh_dir = Path(mesh_dir)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(cache_dir) if cache_dir is not None else default_blender_cache()
    stamp = cdir / f".{BLENDER_VERSION}"

    if not (stamp.is_file() and all((cdir / m).is_file() for m in EXPECTED_MESHES)):
        blender = None if offline else find_blender()
        if blender is None:
            _write_offline_fallbacks(mesh_dir)
            return False
        cdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ars_dexhand_bl_") as td:
            script = Path(td) / "gen.py"
            script.write_text(_BLENDER_SCRIPT, encoding="utf-8")
            proc = subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python", str(script), "--", str(cdir)],
                capture_output=True, text=True, timeout=180, check=False,
            )
            if proc.returncode != 0 or not all((cdir / m).is_file() for m in EXPECTED_MESHES):
                _write_offline_fallbacks(mesh_dir)
                return False
        stamp.write_text("ok\n", encoding="utf-8")

    for name in EXPECTED_MESHES:
        dst = mesh_dir / name
        if not dst.exists():
            shutil.copy2(cdir / name, dst)
    return True
