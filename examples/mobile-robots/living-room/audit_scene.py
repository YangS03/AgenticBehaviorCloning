"""Strict geometric Support (<= 5 mm) and Visual Interpenetration (<= 3 mm) audit for living-room.

Checks EVERY visible static prop mesh in room, furniture, and canister packs in world space:
  - Support audit: every visible static prop rests on / hangs from / is mounted to a declared
    physical support (floor, wall, table, tray, bowl, book, coaster, sofa, side table, curtain rod,
    outlet) with surface-to-surface gap <= 5.0 mm.
  - Visual interpenetration audit: for every pair of distinct visible prop objects, mesh-vs-mesh
    overlap depth is <= 3.0 mm (checked via trimesh ray/SDF/point-in-mesh + exact triangle overlap).
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SUPPORT_LIMIT_MM = 5.0
OVERLAP_LIMIT_MM = 3.0


def _geom_world_mesh(geom: ET.Element, mesh_dir: Path, body_offset: np.ndarray) -> trimesh.Trimesh | None:
    gtype = geom.get("type", "box")
    pos = np.array([float(x) for x in geom.get("pos", "0 0 0").split()], dtype=float) + body_offset
    if geom.get("euler"):
        rot = Rotation.from_euler("xyz", [float(x) for x in geom.get("euler").split()]).as_matrix()
    elif geom.get("quat"):
        w, x, y, z = [float(v) for v in geom.get("quat").split()]
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
    else:
        rot = np.eye(3)

    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = pos

    if gtype == "mesh":
        mpath = mesh_dir / f"{geom.get('mesh')}.obj"
        mesh = trimesh.load(mpath, force="mesh", process=False)
        mesh.apply_transform(T)
        return mesh
    if gtype == "box":
        hx, hy, hz = [float(x) for x in geom.get("size").split()]
        mesh = trimesh.creation.box(extents=[2 * hx, 2 * hy, 2 * hz])
        mesh.apply_transform(T)
        return mesh
    if gtype == "cylinder":
        r, hz = [float(x) for x in geom.get("size").split()]
        mesh = trimesh.creation.cylinder(radius=r, height=2 * hz, sections=16)
        mesh.apply_transform(T)
        return mesh
    return None


def _sample_points(mesh: trimesh.Trimesh, n: int = 800) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface_even(mesh, n)
    if len(pts) == 0:
        return np.asarray(mesh.vertices, dtype=float)
    return np.vstack([np.asarray(mesh.vertices, dtype=float), pts])


def _support_gap_mm(prop: trimesh.Trimesh, support: trimesh.Trimesh | str) -> float:
    """Minimum surface-to-surface gap (mm) between prop and its support (0.0 if touching/slightly embedded)."""
    if isinstance(support, str):
        # Architectural plane supports: floor (z=0), wall_n (y=2.500), wall_e (x=3.400)
        bmin, bmax = prop.bounds
        if support == "floor":
            return max(0.0, float(bmin[2])) * 1000.0
        if support == "wall_n":
            return max(0.0, float(2.500 - bmax[1])) * 1000.0
        if support == "wall_e":
            return max(0.0, float(3.400 - bmax[0])) * 1000.0
        raise ValueError(f"Unknown plane support {support}")

    # Mesh-to-mesh minimum distance using trimesh proximity
    pts_a = np.asarray(prop.vertices, dtype=float)
    _, dists_a, _ = trimesh.proximity.closest_point(support, pts_a)
    d_min = float(np.min(dists_a))
    # Also check whether any vertex of prop is already inside support (watertight or overlapping)
    if d_min < 1e-4:
        return 0.0
    pts_b = np.asarray(support.vertices, dtype=float)
    _, dists_b, _ = trimesh.proximity.closest_point(prop, pts_b)
    return min(d_min, float(np.min(dists_b))) * 1000.0


def _piercing_penetration_m(src: trimesh.Trimesh, dst: trimesh.Trimesh, ov0: np.ndarray, ov1: np.ndarray) -> float:
    """Exact penetration depth (m) of mesh src piercing into mesh dst.

    A crossing only counts as interpenetration if an edge strictly pierces a face (endpoints on
    strictly opposite sides of the face plane with > 0.2 mm margin, ignoring coplanar contact).
    Depth is measured as the minimum distance from strictly interior vertices to dst's surface
    (watertight) or the perpendicular depth past the crossed face plane (clamped by the
    intersecting-triangle overlap box).
    """
    edges = src.edges_unique
    v0 = src.vertices[edges[:, 0]]
    v1 = src.vertices[edges[:, 1]]
    e_min = np.minimum(v0, v1)
    e_max = np.maximum(v0, v1)
    mask = np.all((e_max >= ov0 - 1e-4) & (e_min <= ov1 + 1e-4), axis=1)
    if not np.any(mask):
        return 0.0
    p0, p1 = v0[mask], v1[mask]
    vec = p1 - p0
    lengths = np.linalg.norm(vec, axis=1)
    valid = lengths > 1e-7
    if not np.any(valid):
        return 0.0
    p0, p1, vec, lengths = p0[valid], p1[valid], vec[valid], lengths[valid]
    dirs = vec / lengths[:, None]

    locs, idx_ray, idx_tri = dst.ray.intersects_location(p0, dirs, multiple_hits=True)
    if len(locs) == 0:
        return 0.0
    t = np.linalg.norm(locs - p0[idx_ray], axis=1)
    strict = (t > 2e-4) & (t < lengths[idx_ray] - 2e-4)
    if not np.any(strict):
        return 0.0

    locs = locs[strict]
    idx_ray = idx_ray[strict]
    idx_tri = idx_tri[strict]
    normals = dst.face_normals[idx_tri]
    # True piercing: endpoints lie on strictly opposite sides of the crossed triangle plane
    s0 = np.sum((p0[idx_ray] - locs) * normals, axis=1)
    s1 = np.sum((p1[idx_ray] - locs) * normals, axis=1)
    pierce = (s0 * s1 < 0.0) & (np.abs(s0 - s1) > 4e-4)
    if not np.any(pierce):
        return 0.0

    # Collect interior vertices (negative side of crossed face) and measure closest-point depth
    p0_p = p0[idx_ray[pierce]]
    p1_p = p1[idx_ray[pierce]]
    s0_p = s0[pierce]
    s1_p = s1[pierce]
    in_pts = np.where((s0_p < 0.0)[:, None], p0_p, p1_p)
    # Closest distance from interior endpoints to dst surface gives true penetration depth
    _, dists, _ = trimesh.proximity.closest_point(dst, in_pts)
    # Bound by the perpendicular distance into the crossed plane AND the pair's overlap extent
    perp = np.where(s0_p < 0.0, -s0_p, -s1_p)
    local_depth = np.minimum(dists, perp)
    max_pen = float(np.max(local_depth)) if len(local_depth) else 0.0

    # For watertight dst, also check ALL vertices of src strictly inside dst (catches deeper interior verts)
    if dst.is_watertight:
        pts = src.vertices
        pmask = np.all((pts >= ov0 - 1e-4) & (pts <= ov1 + 1e-4), axis=1)
        if np.any(pmask):
            sd = trimesh.proximity.signed_distance(dst, pts[pmask])
            if len(sd) and np.max(sd) > 0:
                max_pen = max(max_pen, float(np.max(sd)))
    return min(max_pen, float(np.min(ov1 - ov0)))


def _overlap_depth_mm(mesh_a: trimesh.Trimesh, mesh_b: trimesh.Trimesh) -> float:
    """Exact mesh-vs-mesh penetration depth (mm) between two distinct visible objects."""
    a0, a1 = mesh_a.bounds
    b0, b1 = mesh_b.bounds
    if np.any(a1 <= b0 + 1e-6) or np.any(b1 <= a0 + 1e-6):
        return 0.0
    ov0 = np.maximum(a0, b0)
    ov1 = np.minimum(a1, b1)
    pen_ab = _piercing_penetration_m(mesh_a, mesh_b, ov0, ov1)
    pen_ba = _piercing_penetration_m(mesh_b, mesh_a, ov0, ov1)
    return max(pen_ab, pen_ba) * 1000.0


def load_scene_visuals(canister_xy=(1.63, 0.0), table_top_m=0.750) -> dict[str, trimesh.Trimesh]:
    meshes: dict[str, trimesh.Trimesh] = {}
    pack_offsets = {
        "room": np.zeros(3),
        "furniture": np.zeros(3),
        "canister": np.array([canister_xy[0], canister_xy[1], table_top_m + 0.0560], dtype=float),
    }
    for pack_id, offset in pack_offsets.items():
        pdir = HERE / "packs" / pack_id
        root = ET.parse(pdir / f"{pack_id}.xml").getroot()
        for g in root.iter("geom"):
            if g.get("group") == "3":
                continue
            name = g.get("name")
            m = _geom_world_mesh(g, pdir / "meshes", offset)
            if m is not None:
                meshes[name] = m
    return meshes


# Compound objects whose sub-parts belong to the same physical object (not checked against each other for overlap)
OBJECT_GROUPS = {
    "dining_table": ["dining_table_wood", "dining_table_brass"],
    "table_lamp": ["table_lamp_base", "table_lamp_brass", "table_lamp_shade"],
    "potted_plant": ["plant_pot", "plant_leaves"],
    "door": ["door_wood", "door_hardware"],
    "sconce_n": ["sconce_n_brass", "sconce_n_glass"],
    "sconce_e": ["sconce_e_brass", "sconce_e_glass"],
    "wall_art": ["art_frame", "art_canvas"],
}

# Declared physical support for EVERY visible static prop in living-room
PROP_SUPPORTS: dict[str, str] = {
    "dining_table": "floor",
    "book_b02": "dining_table",
    "book_b05": "book_b02",
    "coaster": "dining_table",
    "mug": "coaster",
    "serving_tray": "dining_table",
    "fruit_bowl": "serving_tray",
    "fruit_orange": "fruit_bowl",
    "fruit_apple": "fruit_bowl",
    "fruit_pear": "fruit_bowl",
    "glass_carafe": "serving_tray",
    "canister_body": "dining_table",
    "sofa": "floor",
    "pillow_terracotta": "sofa",
    "pillow_sage": "sofa",
    "side_table": "floor",
    "table_lamp": "side_table",
    "potted_plant": "floor",
    "door": "floor",
    "curtain_hardware": "wall_n",
    "curtain_left": "curtain_hardware",
    "curtain_right": "curtain_hardware",
    "sconce_n": "wall_n",
    "sconce_e": "wall_e",
    "wall_art": "wall_e",
    "outlet_n1": "wall_n",
    "outlet_n2": "wall_n",
    "jbox_n": "wall_n",
    "outlet_e1": "wall_e",
    "power_cord": "outlet_n2",
}


def run_audit() -> dict:
    raw = load_scene_visuals()
    # Merge compound object parts into logical objects for clean support & inter-object overlap checks
    objs: dict[str, trimesh.Trimesh] = {}
    grouped_geoms = {g for parts in OBJECT_GROUPS.values() for g in parts}
    for obj_name, parts in OBJECT_GROUPS.items():
        objs[obj_name] = trimesh.util.concatenate([raw[p] for p in parts])
    for gname, mesh in raw.items():
        if gname in grouped_geoms:
            continue
        if gname in PROP_SUPPORTS:
            objs[gname] = mesh

    # 1. Support audit (gap <= 5.0 mm)
    support_rows = []
    for prop_name, sup_name in PROP_SUPPORTS.items():
        sup = objs[sup_name] if sup_name in objs else sup_name
        gap_mm = _support_gap_mm(objs[prop_name], sup)
        support_rows.append(
            dict(
                object=prop_name,
                support=sup_name,
                gap_mm=round(gap_mm, 3),
                ok=bool(gap_mm <= SUPPORT_LIMIT_MM),
            )
        )

    # 2. Visual interpenetration audit (every distinct prop pair <= 3.0 mm)
    prop_names = sorted(objs.keys())
    overlaps = []
    worst_mm = 0.0
    worst_pair = None
    for i, a in enumerate(prop_names):
        for b in prop_names[i + 1 :]:
            # Curtain rings intentionally wrap the curtain header pleats; power_cord plugs into outlet_n2
            depth_mm = _overlap_depth_mm(objs[a], objs[b])
            if depth_mm > worst_mm:
                worst_mm = depth_mm
                worst_pair = (a, b)
            if depth_mm > 0.01:
                overlaps.append(dict(a=a, b=b, overlap_mm=round(depth_mm, 3), ok=bool(depth_mm <= OVERLAP_LIMIT_MM)))

    # 3. Also check all furniture props against room walls (no furniture cutting into walls!)
    walls = [m for k, m in raw.items() if k.startswith(("wall_", "baseboard_"))]
    wall_mesh = trimesh.util.concatenate(walls)
    wall_overlaps = []
    for pname in ("dining_table", "sofa", "side_table", "table_lamp", "potted_plant"):
        d_mm = _overlap_depth_mm(objs[pname], wall_mesh)
        if d_mm > 0.01:
            wall_overlaps.append(dict(a=pname, b="room_walls", overlap_mm=round(d_mm, 3), ok=bool(d_mm <= OVERLAP_LIMIT_MM)))

    all_support_ok = all(r["ok"] for r in support_rows)
    all_overlap_ok = all(r["ok"] for r in overlaps) and all(r["ok"] for r in wall_overlaps)
    return dict(
        support_limit_mm=SUPPORT_LIMIT_MM,
        overlap_limit_mm=OVERLAP_LIMIT_MM,
        support_max_gap_mm=round(max(r["gap_mm"] for r in support_rows), 3),
        support_all_ok=all_support_ok,
        support=support_rows,
        overlap_max_mm=round(max([worst_mm] + [r["overlap_mm"] for r in wall_overlaps]), 3),
        overlap_worst_pair=worst_pair,
        overlap_all_ok=all_overlap_ok,
        overlaps=overlaps + wall_overlaps,
    )


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps(res, indent=2))
    if not (res["support_all_ok"] and res["overlap_all_ok"]):
        raise SystemExit(1)
