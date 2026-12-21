"""Reachable link surface advice. Measure compiled geometry, independent of the pack source or fit record."""
import numpy as np

from ars.world.assets.mjcf.surface import SHOWN_GEOM_GROUPS, geom_world_mesh, hull_equations, inside_geom


def _samples(mesh, seed, count):
    import trimesh
    points, faces = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return points, mesh.face_normals[faces]


def _distance(points, target):
    # Distances to triangles, not to another sparse sample (large flat surfaces must read zero).
    return max((float(target.nearest.on_surface(points[i:i+128])[1].max())
                for i in range(0, len(points), 128)), default=0.0)


def _deviation(m, d, visual, collision, probe):
    import trimesh
    from mujoco import mjtGeom as G
    meshes = {g: trimesh.Trimesh(*geom_world_mesh(m, d, g), process=False) for g in visual | collision}
    pieces = {g: mesh.convex_hull if m.geom_type[g] == G.mjGEOM_MESH else mesh
              for g, mesh in meshes.items() if g in collision}
    vis = trimesh.util.concatenate([meshes[g] for g in sorted(visual)])
    col = trimesh.util.concatenate(list(pieces.values()))
    # Sample every part, even a small handle on a large cabinet.
    count = max(16, 1024 // max(len(visual), len(collision)))
    points = np.vstack([_samples(meshes[g], g, count)[0] for g in sorted(visual)])
    worst = _distance(points, col)
    planes = {}
    for g, piece in pieces.items():
        points, normals = _samples(piece, g, count)
        outside = points + probe * normals
        keep = np.ones(len(points), dtype=bool)
        for other in collision - {g}:
            idx = np.flatnonzero(keep & (np.linalg.norm(outside - d.geom_xpos[other], axis=1) <= m.geom_rbound[other]))
            if not len(idx):
                continue
            if m.geom_type[other] == G.mjGEOM_MESH and other not in planes:
                planes[other] = hull_equations(m, other)
            keep[idx] = ~inside_geom(m, d, other, outside[idx], hull_eq=planes.get(other))
        worst = max(worst, _distance(points[keep], vis))
    return worst


def link_reports(ctx, name, m, d, boxes, reachable):
    from mujoco import mjtGeom as G
    reports = []
    for b in sorted({m.geom_bodyid[g] for g in boxes}):
        geoms = {g for g in np.flatnonzero(m.geom_bodyid == b)
                 if int(G.mjGEOM_SPHERE) <= m.geom_type[g] <= int(G.mjGEOM_MESH)}
        collision = geoms.intersection(boxes)
        visual = {g for g in geoms if m.geom_group[g] in SHOWN_GEOM_GROUPS and m.geom_rgba[g, 3] > 0}
        if not collision or not visual or (visual == collision and all(m.geom_type[g] != G.mjGEOM_MESH for g in visual)):
            continue
        lo, hi = zip(*(boxes[g] for g in collision))
        if not reachable(np.min(lo, axis=0), np.max(hi, axis=0)):
            continue
        dev = _deviation(m, d, visual, collision, ctx.th("COL-02", "surface_probe_m"))
        if round(dev, 6) > ctx.th("COL-02", "deviation_max_m"):
            reports.append(f"{name}/{m.body(b).name or b}: convex collision deviates {dev * 1000:.2f} mm from visual")
    return reports
