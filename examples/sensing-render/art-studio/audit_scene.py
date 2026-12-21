"""Strict geometric Support (<= 5 mm) and Visual Interpenetration (<= 3 mm) audit for art-studio."""
from __future__ import annotations

import json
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
        mesh = trimesh.load(mesh_dir / f"{geom.get('mesh')}.obj", force="mesh", process=False)
        mesh.apply_transform(T)
        return mesh
    if gtype == "box":
        hx, hy, hz = [float(x) for x in geom.get("size").split()]
        mesh = trimesh.creation.box(extents=[2 * hx, 2 * hy, 2 * hz])
        mesh.apply_transform(T)
        return mesh
    return None


def _support_gap_mm(prop: trimesh.Trimesh, support: trimesh.Trimesh | str) -> float:
    if isinstance(support, str):
        bmin, bmax = prop.bounds
        if support == "floor":
            return max(0.0, float(bmin[2])) * 1000.0
        if support == "ceiling":
            return max(0.0, float(2.980 - bmax[2])) * 1000.0
        if support == "wall_n":
            return max(0.0, float(2.700 - bmax[1])) * 1000.0
        if support == "wall_e":
            return max(0.0, float(3.100 - bmax[0])) * 1000.0
        if support == "wall_s":
            return max(0.0, float(bmin[1] - (-2.660))) * 1000.0
        if support == "sill":
            return max(0.0, float(bmin[2] - 0.880)) * 1000.0
        raise ValueError(f"Unknown plane support {support}")

    pts_a = np.asarray(prop.vertices, dtype=float)
    _, dists_a, _ = trimesh.proximity.closest_point(support, pts_a)
    d_min = float(np.min(dists_a))
    if d_min < 1e-4:
        return 0.0
    pts_b = np.asarray(support.vertices, dtype=float)
    _, dists_b, _ = trimesh.proximity.closest_point(prop, pts_b)
    return min(d_min, float(np.min(dists_b))) * 1000.0


def _piercing_penetration_m(src: trimesh.Trimesh, dst: trimesh.Trimesh, ov0: np.ndarray, ov1: np.ndarray) -> float:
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

    locs, idx_ray, idx_tri = locs[strict], idx_ray[strict], idx_tri[strict]
    normals = dst.face_normals[idx_tri]
    s0 = np.sum((p0[idx_ray] - locs) * normals, axis=1)
    s1 = np.sum((p1[idx_ray] - locs) * normals, axis=1)
    pierce = (s0 * s1 < 0.0) & (np.abs(s0 - s1) > 4e-4)
    if not np.any(pierce):
        return 0.0

    p0_p, p1_p = p0[idx_ray[pierce]], p1[idx_ray[pierce]]
    s0_p, s1_p = s0[pierce], s1[pierce]
    in_pts = np.where((s0_p < 0.0)[:, None], p0_p, p1_p)
    _, dists, _ = trimesh.proximity.closest_point(dst, in_pts)
    perp = np.where(s0_p < 0.0, -s0_p, -s1_p)
    local_depth = np.minimum(dists, perp)
    max_pen = float(np.max(local_depth)) if len(local_depth) else 0.0
    if dst.is_watertight:
        pts = src.vertices
        pmask = np.all((pts >= ov0 - 1e-4) & (pts <= ov1 + 1e-4), axis=1)
        if np.any(pmask):
            sd = trimesh.proximity.signed_distance(dst, pts[pmask])
            if len(sd) and np.max(sd) > 0:
                max_pen = max(max_pen, float(np.max(sd)))
    return min(max_pen, float(np.min(ov1 - ov0)))


def _overlap_depth_mm(mesh_a: trimesh.Trimesh, mesh_b: trimesh.Trimesh) -> float:
    a0, a1 = mesh_a.bounds
    b0, b1 = mesh_b.bounds
    if np.any(a1 <= b0 + 1e-6) or np.any(b1 <= a0 + 1e-6):
        return 0.0
    ov0 = np.maximum(a0, b0)
    ov1 = np.minimum(a1, b1)
    return max(_piercing_penetration_m(mesh_a, mesh_b, ov0, ov1), _piercing_penetration_m(mesh_b, mesh_a, ov0, ov1)) * 1000.0


OBJECT_GROUPS = {
    "pedestal_a": ["pedestal_a_body", "pedestal_a_cap"],
    "spot_lamp": ["lamp_metal", "lamp_chrome", "lamp_bulb"],
    "hifi_tower_0": ["hifi_cab_0", "hifi_drv_0", "hifi_trim_0"],
    "hifi_tower_1": ["hifi_cab_1", "hifi_drv_1", "hifi_trim_1"],
    "birch_spk_lo_unit": ["birch_spk_lo", "birch_drv_lo"],
    "birch_spk_hi_unit": ["birch_spk_hi", "birch_drv_hi"],
    "amp_unit": ["amp_silver", "amp_detail"],
}

PROP_SUPPORTS = {
    "ceiling_lamp": "ceiling",
    "stone_col_ne": "floor",
    "radiator_0": "wall_n",
    "radiator_1": "wall_n",
    "sill_spray_0": "sill",
    "sill_paint_0": "sill",
    "sill_paint_1": "sill",
    "sill_jar_1": "sill",
    "yellow_conduit": "wall_e",
    "floor_cables": "floor",
    "wall_outlet_e": "wall_e",
    "power_strip": "floor",
    "clutter_spray_0": "floor",
    "clutter_paint_e": "floor",
    "clutter_jar_e": "floor",
    "fg_easel": "floor",
    "hifi_tower_0": "floor",
    "hifi_tower_1": "floor",
    "birch_spk_lo_unit": "floor",
    "birch_spk_hi_unit": "birch_spk_lo_unit",
    "hifi_bench": "floor",
    "amp_unit": "hifi_bench",
    "deck_black": "hifi_bench",
    "cassette_player": "hifi_bench",
    "easel_wood": "floor",
    "dartboard": "wall_s",
    "pedestal_a": "floor",
    "sculpt_base": "pedestal_a",
    "brass_sculpture": "sculpt_base",
    "pedestal_b_body": "floor",
    "glass_vessel": "pedestal_b_body",
    "orb_stand": "pedestal_b_body",
    "vessel_body": "pedestal_b_body",
    "pedestal_c_body": "floor",
    "marble_bust": "pedestal_c_body",
    "spot_lamp": "floor",
}


def run_audit() -> dict:
    import build_assets

    raw: dict[str, trimesh.Trimesh] = {}
    pack_offsets = {
        "studio": np.zeros(3),
        "pedestals": np.zeros(3),
        "vessel": np.array(build_assets.VESSEL_START_POS, dtype=float),
    }
    for pack_id, offset in pack_offsets.items():
        pdir = HERE / "packs" / pack_id
        root = ET.parse(pdir / f"{pack_id}.xml").getroot()
        for g in root.iter("geom"):
            if g.get("group") == "3":
                continue
            m = _geom_world_mesh(g, pdir / "meshes", offset)
            if m is not None:
                raw[g.get("name")] = m

    objs: dict[str, trimesh.Trimesh] = {}
    grouped = {g for parts in OBJECT_GROUPS.values() for g in parts}
    for name, parts in OBJECT_GROUPS.items():
        objs[name] = trimesh.util.concatenate([raw[p] for p in parts])
    for gname, mesh in raw.items():
        if gname not in grouped and gname in PROP_SUPPORTS:
            objs[gname] = mesh

    support_rows = []
    for pname, sname in PROP_SUPPORTS.items():
        sup = objs[sname] if sname in objs else sname
        gap = _support_gap_mm(objs[pname], sup)
        support_rows.append(dict(object=pname, support=sname, gap_mm=round(gap, 3), ok=bool(gap <= SUPPORT_LIMIT_MM)))

    prop_names = sorted(objs.keys())
    overlaps = []
    worst_mm = 0.0
    worst_pair = None
    for i, a in enumerate(prop_names):
        for b in prop_names[i + 1 :]:
            d = _overlap_depth_mm(objs[a], objs[b])
            if d > worst_mm:
                worst_mm = d
                worst_pair = (a, b)
            if d > 0.01:
                overlaps.append(dict(a=a, b=b, overlap_mm=round(d, 3), ok=bool(d <= OVERLAP_LIMIT_MM)))

    # Check floor-standing furniture/pedestals against walls
    walls = [m for k, m in raw.items() if k.startswith("wall_")]
    wall_mesh = trimesh.util.concatenate(walls)
    for pname in ("pedestal_a", "pedestal_b_body", "pedestal_c_body", "spot_lamp", "hifi_bench", "hifi_tower_0", "hifi_tower_1", "easel_wood", "fg_easel"):
        d = _overlap_depth_mm(objs[pname], wall_mesh)
        if d > 0.01:
            overlaps.append(dict(a=pname, b="room_walls", overlap_mm=round(d, 3), ok=bool(d <= OVERLAP_LIMIT_MM)))
            if d > worst_mm:
                worst_mm = d
                worst_pair = (pname, "room_walls")

    return dict(
        support_limit_mm=SUPPORT_LIMIT_MM,
        overlap_limit_mm=OVERLAP_LIMIT_MM,
        support_max_gap_mm=round(max(r["gap_mm"] for r in support_rows), 3),
        support_all_ok=all(r["ok"] for r in support_rows),
        support=support_rows,
        overlap_max_mm=round(worst_mm, 3),
        overlap_worst_pair=worst_pair,
        overlap_all_ok=all(r["ok"] for r in overlaps),
        overlaps=overlaps,
    )


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps(res, indent=2))
    if not (res["support_all_ok"] and res["overlap_all_ok"]):
        raise SystemExit(1)
