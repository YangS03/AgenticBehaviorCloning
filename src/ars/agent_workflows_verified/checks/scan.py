"""Scan checks: FRM-01 floor height, GEO-03 visible-surface F-score, GEO-04 floor support.

Distances use scan vertices, not the scan surface: the error is about half an edge length (~7 mm near K01).
"""
import time

import numpy as np

from ars.base.contracts.scene.config import implicit_ground_height

from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.checks import coverage
from ars.agent_workflows_verified.checks.common import V, guarded, write_module
from ars.agent_workflows_verified.checks.model import geom_world_mesh, is_collision, is_visual, sample_geoms
from ars.agent_workflows_verified.checks.mj import Scene

LEVEL = "scan"


def floor_height(vertices, faces, near=None):
    """Independent floor estimate: mode (5 mm bins) of upward-facing vertex heights in the lowest 0.3 m."""
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    normals = mesh.vertex_normals
    up = normals[:, 2] > 0.95
    v = vertices[up]
    if near is not None:
        lo, hi = near
        v = v[np.all((v[:, :2] >= lo[:2] - 2.0) & (v[:, :2] <= hi[:2] + 2.0), axis=1)]
    if len(v) < 100:
        return None, {"upward_vertices": int(len(v))}
    z = v[:, 2]
    base = float(np.percentile(z, 1))
    band = z[z <= base + 0.3]
    hist, edges = np.histogram(band, bins=np.arange(band.min(), band.max() + 0.01, 0.005))
    mode = float(edges[np.argmax(hist)] + 0.0025)
    estimate = float(np.median(band[np.abs(band - mode) <= 0.01]))
    return estimate, {"upward_vertices": int(len(v)), "band_vertices": int(len(band)), "mode_m": round(mode, 4)}


def _frames(ctx):
    return ctx.ws.source_frames()


def visible_mask(points, normals, frames, occluders, tol, scale=8, max_frames=60):
    """Points seen by at least one input camera, using a coarse point z-buffer of points + occluders."""
    from ars.agent_workflows_verified.scene_tools.lib import project
    seen = np.zeros(len(points), bool)
    centre = points.mean(0)
    usable = []
    for f in frames.values():
        uv, z = project(f.K, f.c2w, [centre])
        if z[0] > 0.1 and 0 <= uv[0, 0] < f.width and 0 <= uv[0, 1] < f.height:
            usable.append(f)
    if len(usable) > max_frames:
        usable = [usable[i] for i in np.linspace(0, len(usable) - 1, max_frames).astype(int)]
    allp = np.concatenate([points, occluders])
    for f in usable:
        W, H = f.width // scale, f.height // scale
        uv, z = project(f.K, f.c2w, allp)
        q = np.floor(uv / scale).astype(np.int64)
        ok = (z > 0.05) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        zb = np.full(W * H, np.inf)
        np.minimum.at(zb, q[ok, 1] * W + q[ok, 0], z[ok])
        n = len(points)
        pq, pz, pok = q[:n], z[:n], ok[:n]
        facing = np.einsum("ij,ij->i", normals, f.c2w[:3, 3] - points) > 0
        idx = np.where(pok & facing)[0]
        seen[idx] |= pz[idx] <= zb[pq[idx, 1] * W + pq[idx, 0]] + tol
    return seen, len(usable)


def support_surface(ctx, sc, obj, d, vertices):
    """Highest collision top below the object's centre, clipped to its XY footprint."""
    from scipy.spatial import ConvexHull
    height = implicit_ground_height(ctx.scene)
    name = "recon_ground" if height is not None else None
    footprint = ConvexHull(vertices[:, :2]).equations
    ceiling = (vertices[:, 2].min() + vertices[:, 2].max()) / 2
    for other in ctx.objects:
        if other.name == obj.name or (other.sidecar or {}).get("support") not in ("floor", "architectural"):
            continue
        for g in sc.idx[other.name].geom_ids:
            if not is_collision(sc.m, g):
                continue
            mesh = geom_world_mesh(sc.m, d, g)
            if mesh is None:
                continue
            v, f = mesh
            if v[:, 2].min() > vertices[:, 2].min():
                continue
            for triangle in v[f]:
                if np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])[2] <= 0:
                    continue
                polygon = list(triangle)
                for a, b, c in footprint:
                    clipped = []
                    for p, q in zip(polygon, polygon[1:] + polygon[:1]):
                        dp, dq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
                        if dp <= 0:
                            clipped.append(p)
                        if (dp < 0 < dq) or (dq < 0 < dp):
                            clipped.append(p + dp / (dp - dq) * (q - p))
                    polygon = clipped
                if polygon:
                    top = max(p[2] for p in polygon)
                    if top <= ceiling and (height is None or height < top):
                        height, name = float(top), sc.m.geom(g).name
    return height, name


def run(ctx):
    started = time.monotonic()
    from scipy.spatial import cKDTree
    from ars.agent_workflows_verified.scene_tools.lib import load_scan
    verdicts, details = [], {}
    if profiles.load(ctx.ws.profile)["requires"]["scan"]:  # video profiles get VIS-07 from the video module
        verdicts += coverage.check(ctx)
    scan_path = ctx.ws.config["inputs"].get("scan")
    if not scan_path:
        verdicts += [V(i, "scene", "unknown", LEVEL, reason="no scan in the inputs") for i in ("FRM-01",)]
        verdicts += [V("GEO-04", obj.name, "n/a", LEVEL, reason="no scan in the inputs") for obj in ctx.objects]
        return write_module(ctx, "scan", verdicts, details, started), verdicts
    V_, F_ = load_scan(scan_path)
    sc = Scene(ctx) if ctx.objects else None
    near = None
    if sc:
        d = sc.set_state("closed")
        pts = np.concatenate([geom_world_mesh(sc.m, d, g)[0] for i in sc.idx.values() for g in i.geom_ids
                              if geom_world_mesh(sc.m, d, g) is not None])
        near = (pts.min(0), pts.max(0))

    def frm01():
        lim = ctx.th("FRM-01", "ground_abs_max_m")
        est, info = floor_height(V_, F_, near)
        details["floor"] = info
        if est is None:
            return [V("FRM-01", "scene", "unknown", LEVEL, reason="too few upward scan vertices", measure=info)]
        diff = abs(float(ctx.scene.get("ground_height", 0.0)) - est)
        return [V("FRM-01", "scene", "pass" if diff <= lim else "fail", LEVEL, threshold=lim,
                  measure={"ground_height": ctx.scene.get("ground_height", 0.0), "scan_floor_m": round(est, 4), "diff_m": round(diff, 4)})]
    verdicts += guarded("FRM-01", "scene", LEVEL, frm01)

    samples, trees = {}, {}

    def model_samples(obj):
        if obj.name not in samples:
            d = sc.set_state("closed")
            vis = [g for g in sc.idx[obj.name].geom_ids if is_visual(sc.m, g)]
            samples[obj.name] = sample_geoms(sc.m, d, vis, 0.005)[:2]
            trees[obj.name] = cKDTree(samples[obj.name][0])
        return samples[obj.name]

    def object_support(obj, d, fallback):
        col = [geom_world_mesh(sc.m, d, g) for g in sc.idx[obj.name].geom_ids if is_collision(sc.m, g)]
        vertices = [mesh[0] for mesh in col if mesh is not None]
        return support_surface(ctx, sc, obj, d, np.concatenate(vertices) if vertices else fallback)

    for obj in ctx.objects:
        idx = sc.idx[obj.name]
        m = sc.m

        def geo03():
            tau, fmin = ctx.th("GEO-03", "tau_m"), ctx.th("GEO-03", "fscore_min")
            d = sc.set_state("closed")
            pts, nrm = model_samples(obj)
            lo, hi = pts.min(0) - tau, pts.max(0) + tau
            region = V_[np.all((V_ >= lo) & (V_ <= hi), axis=1)]
            local = V_[np.all((V_ >= lo - 0.5) & (V_ <= hi + 0.5), axis=1)]
            if len(region) == 0:
                return [V("GEO-03", obj.name, "fail", LEVEL, reason="no scan vertices inside the object region")]
            seen, used = visible_mask(pts, nrm, _frames(ctx), local, tau)
            if not seen.any():
                return [V("GEO-03", obj.name, "unknown", LEVEL, reason="no model surface visible from any input camera")]
            precision = float(np.mean(cKDTree(local).query(pts[seen])[0] <= tau))
            distances = trees[obj.name].query(region)[0]
            owned = np.ones(len(region), bool)
            for other in ctx.objects:
                if other.name != obj.name:
                    model_samples(other)
                    owned &= distances < trees[other.name].query(region)[0]
            support_z, support_name = object_support(obj, d, pts)
            support_band = np.abs(region[:, 2] - support_z) <= tau if support_z is not None else np.zeros(len(region), bool)
            attributed = owned & ~support_band
            counts = {"region_scan_vertices": len(region), "attributed_scan_vertices": int(attributed.sum()),
                      "excluded_scan_vertices": int((~attributed).sum()),
                      "other_model_scan_vertices": int((~owned).sum()),
                      "support_band_scan_vertices": int((owned & support_band).sum()), "support_name": support_name}
            if not attributed.any():
                return [V("GEO-03", obj.name, "unknown", LEVEL, reason="no scan vertices attributed outside the support band",
                          measure=counts)]
            recall = float(np.mean(distances[attributed] <= tau))
            f = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
            return [V("GEO-03", obj.name, "pass" if f >= fmin else "fail", LEVEL, threshold={"tau_m": tau, "fscore_min": fmin},
                      measure={"fscore": round(f, 4), "precision": round(precision, 4), "recall": round(recall, 4),
                               "visible_samples": int(seen.sum()), "samples": len(pts), **counts,
                               "frames_used": used,
                               "method": "vertex approximation; precision: 1/8-resolution visibility; recall: nearest model, excluding support band"})]
        verdicts += guarded("GEO-03", obj.name, LEVEL, geo03)

        def geo04():
            support = (obj.sidecar or {}).get("support")
            if support is None:
                return [V("GEO-04", obj.name, "unknown", LEVEL, reason="sidecar has no `support` field")]
            if support != "floor":
                return [V("GEO-04", obj.name, "n/a", LEVEL, reason=f"support is {support!r}, not floor; only floor support is checked in V1")]
            gmax, pmax = ctx.th("GEO-04", "gap_max_m"), ctx.th("GEO-04", "penetration_max_m")
            d = sc.set_state("closed")
            col = [g for g in idx.geom_ids if is_collision(m, g)]
            if not col:
                return [V("GEO-04", obj.name, "unknown", LEVEL, reason="no collision geometry: the floor gap is measured on collision geoms")]
            low = min(float(geom_world_mesh(m, d, g)[0][:, 2].min()) for g in col)
            vertices = np.concatenate([geom_world_mesh(m, d, g)[0] for g in col])
            support_z, support_name = object_support(obj, d, vertices)
            ground_gap = low - float(ctx.scene.get("ground_height", 0.0))
            if support_z is None:
                return [V("GEO-04", obj.name, "fail", LEVEL, reason="no supporting collision surface")]
            gap = low - support_z
            return [V("GEO-04", obj.name, "pass" if -pmax <= gap <= gmax else "fail", LEVEL,
                      threshold={"gap_max_m": gmax, "penetration_max_m": pmax},
                      measure={"gap_m": round(gap, 4), "ground_gap_m": round(ground_gap, 4),
                               "support_gap_m": round(gap, 4), "support_name": support_name})]
        verdicts += guarded("GEO-04", obj.name, LEVEL, geo04)
    return write_module(ctx, "scan", verdicts, details, started), verdicts
