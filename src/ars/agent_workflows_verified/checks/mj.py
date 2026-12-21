"""Model-level checks in plain MuJoCo (parent-child contact filtering disabled).

PHY-01/02a/03/11, COL-02/06, ART-01/03a/04/05a/06/07/08/08b/10a/15/15b/17, ART-16 (checks/mechanisms.py). Model-level results do not imply ARS-level results.
"""
import time

import mujoco
import numpy as np

from ars.world.assets.mjcf.surface import (exposed_samples as _exposed_samples,
                                         hull_equations as _hull_equations,
                                         surface_deviation as _surface_deviation)
from ars.agent_workflows_verified.checks import scope
from ars.agent_workflows_verified.checks.common import NO_JOINT, UNLIMITED_HINGE, V, Missing, guarded, worst, write_module
from ars.world.assets.mjcf.surface import floating_parts, penetrations
from ars.agent_workflows_verified.checks.model import (FREE, HINGE, SLIDE, ObjectModel, RobotHold, WorldIndex, build_world, geom_world_mesh,
                                inside_geom, is_collision, is_visual, sample_geoms, scene_robots)

LEVEL = "model"
RANGE_ITEMS = ("ART-06", "ART-07", "ART-08", "ART-08b")  # items that sweep or judge a joint's range
BOUND_TOL = 1e-6  # deg or fraction: a range written as 1.57079632679 rad is 90 deg, not 89.99999999979
_SCAN = {}


def scan_vertices(ctx):
    path = ctx.ws.config["inputs"].get("scan")
    if not path:
        return None
    if path not in _SCAN:
        from ars.agent_workflows_verified.scene_tools.lib import load_scan
        _SCAN[path] = load_scan(path)[0]
    return _SCAN[path]


class Scene:
    """Composed world plus per-object lookups; set_state applies closed/open/override per object. With `robots`, the
    given scene robots (scene_robots) are in the world too, held at their start pose (RobotHold): use `step`."""

    def __init__(self, ctx, robots=()):
        self.ctx = ctx
        self.m = build_world(ctx, robots=robots)
        self.d = mujoco.MjData(self.m)
        self.oms = {o.name: ObjectModel(o) for o in ctx.objects}
        self.idx = {o.name: WorldIndex(self.m, o) for o in ctx.objects}
        self.ground = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "recon_ground")
        self.hold = RobotHold(self.m, robots) if robots else None

    def set_state(self, which="closed", override=None, owner=None):
        mujoco.mj_resetData(self.m, self.d)
        for name, om in self.oms.items():
            self.idx[name].set_state(self.d, om, om.state(which, override if name == owner else None))
        if self.hold:
            self.hold.start(self.d)
            self.hold.apply(self.d)
        mujoco.mj_forward(self.m, self.d)
        return self.d

    def step(self, d):
        mujoco.mj_step(self.m, d)
        if self.hold:
            self.hold.apply(d)


def _verts(m, d, geoms):
    meshes = [geom_world_mesh(m, d, g) for g in geoms]
    meshes = [x[0] for x in meshes if x is not None]
    return np.concatenate(meshes) if meshes else np.zeros((0, 3))


def _role_geoms(obj, idx, role, within=None):
    """Geoms tagged with role directly (geom name) or through their body (body name)."""
    names = obj.names_with_role(role)
    out = []
    for gname, g in idx.geoms.items():
        body = idx.m.body(idx.m.geom_bodyid[g]).name[len(idx.prefix):]
        if gname in names or body in names:
            if within is None or g in within:
                out.append(g)
    return out


def soft_supported(ctx):
    """{object: support} for objects resting on a soft body, directly or through other objects: the MJCF has no soft
    bodies, so they would fall there; PHY-02b settles them in ARS."""
    soft, found = {s["name"] for s in ctx.scene.get("softs") or []}, {}
    supports = {o.name: (o.sidecar or {}).get("support") for o in ctx.objects}
    while True:
        more = {k: v for k, v in supports.items() if k not in found and isinstance(v, str) and (v in soft or v in found)}
        if not more:
            return found
        found.update(more)


def _phy11(ctx, sc):
    """Closed and open (every limited joint at its far limit): a part may touch its holder in one state only."""
    lim = ctx.th("PHY-11", "gap_max_m")
    objects = {name: idx.bodies.values() for name, idx in sc.idx.items()}
    worst_rows = {}
    for state in ("closed", "open"):
        for r in floating_parts(sc.m, sc.set_state(state), objects, skip=set(soft_supported(ctx))):
            if r["part"] not in worst_rows or r["gap_m"] > worst_rows[r["part"]]["gap_m"]:
                worst_rows[r["part"]] = dict(r, state=state)
    rows = list(worst_rows.values())
    bad = sorted((r for r in rows if r["gap_m"] > lim), key=lambda r: -r["gap_m"])
    reason = None
    if bad:
        listed = "; ".join(f"{r['part']} is {r['gap_m']:.3f} m from {r['held_by']} ({r['state']})" for r in bad[:10])
        reason = (f"{listed}. Each part must touch what holds it: add the geometry that joins them (shaft, boss, "
                  "barrel, bracket, hinge leaf) or move the part until it touches; an object must rest on the ground, "
                  "another object or a robot at its start pose (gaps are capped at 0.1 m).")
    return [V("PHY-11", "scene", "fail" if bad else "pass", LEVEL, threshold=lim,
              measure={"checked": len(rows), "floating": bad[:20]}, reason=reason)]


def scene_checks(ctx, sc):
    out = []
    th1 = ctx.th("PHY-01", "penetration_max_m")
    d = sc.set_state("closed")
    pens = [(a, b, p) for a, b, p in penetrations(sc.m, d) if sc.ground not in (a, b) and sc.m.geom_bodyid[a] != sc.m.geom_bodyid[b]]
    worst_pen = max([p for _, _, p in pens], default=0.0)
    out.append(V("PHY-01", "scene", "pass" if worst_pen <= th1 else "fail", LEVEL, threshold=th1,
                 measure={"max_penetration_m": worst_pen, "pairs": [[sc.m.geom(a).name, sc.m.geom(b).name, round(p, 5)]
                                                                    for a, b, p in sorted(pens, key=lambda x: -x[2])[:5]]}))
    # PHY-11: the scene's robots hold their start pose, so an object may rest on a robot (a cube on a palm)
    robots = scene_robots(ctx)
    sc = Scene(ctx, robots) if robots else sc
    out += guarded("PHY-11", "scene", LEVEL, lambda: _phy11(ctx, sc))
    from ars.agent_workflows_verified.checks.stability import verdict
    out += guarded("PHY-02a", "scene", LEVEL, lambda: [verdict(ctx, "PHY-02a", LEVEL)])
    return out


def collider_deviation(m, d, visual, collision, colliders, probe, hulls):
    pv, _, visual_ids = sample_geoms(m, d, sorted(visual), 0.002)
    pc, collision_ids = _exposed_samples(m, d, collision, colliders, probe, hulls=hulls, with_owners=True)
    if not len(pc):
        return None
    deviation, (side, index) = _surface_deviation(pv, pc, with_sample=True)
    points, ids = ((pv, visual_ids), (pc, collision_ids))[side]
    geom = int(ids[index])
    return dict(deviation_m=deviation, worst_geom=m.geom(geom).name or f"geom[{geom}]",
                sample_world_m=points[index].tolist())


def object_checks(ctx, sc, obj, scan):
    out, detail = [], {}
    om, idx, m = sc.oms[obj.name], sc.idx[obj.name], sc.m
    handles = set(_role_geoms(obj, idx, "handle"))
    col = [g for g in idx.geom_ids if is_collision(m, g)]
    carcass = [g for g in _role_geoms(obj, idx, "carcass") if is_collision(m, g)]

    def phy03():
        sm = om.model
        dens_lo, dens_hi = ctx.th("PHY-03", "density_kg_m3")
        materials = ctx.th("PHY-03", "material_density_kg_m3")
        params = (obj.sidecar or {}).get("params", {})
        mass_lo = mass_hi = 0.0
        tol = ctx.th("PHY-03", "inertia_tol")
        from ars.agent_workflows_verified.checks.model import geom_volume
        total = float(sum(sm.body_mass[1:]))
        problems, densities, density_bounds = [], {}, {}
        for b in range(1, sm.nbody):
            bname = sm.body(b).name
            geoms = [g for g in range(sm.ngeom) if sm.geom_bodyid[g] == b]
            solid = [g for g in geoms if is_collision(sm, g)] or geoms
            volume = lo = hi = 0.0
            for g in solid:
                v = geom_volume(sm, g)
                entry = params.get(f"{sm.geom(g).name}.friction") or {}
                material = entry.get("material", "").lower() if entry.get("level") == "prior" else ""
                bounds = materials.get(material, [dens_lo, dens_hi])
                if bounds is None:
                    raise Missing(f"PHY-03.material_density_kg_m3.{material} is not set in thresholds.json")
                volume += v
                lo += v * bounds[0]
                hi += v * bounds[1]
            mass_lo += lo
            mass_hi += hi
            if volume > 0:
                rho = float(sm.body_mass[b] / volume)
                densities[bname] = round(rho, 1)
                density_bounds[bname] = [lo / volume, hi / volume]
                if not lo <= sm.body_mass[b] <= hi:
                    problems.append(f"{bname} density {rho:.0f} kg/m3")
            a, bb, c = sm.body_inertia[b]
            if min(a, bb, c) <= 0 or a + bb < c - tol or a + c < bb - tol or bb + c < a - tol:
                problems.append(f"{bname} inertia {[float(x) for x in sm.body_inertia[b]]} invalid")
        if not mass_lo <= total <= mass_hi:
            problems.append(f"total mass {total:.2f} kg")
        return [V("PHY-03", obj.name, "pass" if not problems else "fail", LEVEL,
                  threshold={"density_kg_m3": density_bounds, "total_mass_kg": [mass_lo, mass_hi], "inertia_tol": tol},
                  measure={"total_mass_kg": round(total, 3), "density_kg_m3": densities, "problems": problems})]
    out += guarded("PHY-03", obj.name, LEVEL, phy03)

    def col02():
        # An asset-library MJCF pack keeps the library's collision geometry; its COL-02 is the library's own record
        # (internal bookkeeping, not shown to agents). The scene is judged by its behaviour: PHY-01/02/11, trials, Goals.
        source = (obj.sidecar or {}).get("asset_source") or {}
        if source.get("library_id") and source.get("format") == "mjcf":
            return [V("COL-02", obj.name, "n/a", LEVEL, reason="asset library pack: collision fidelity is recorded by the library")]
        res = []
        lim = ctx.th("COL-02", "deviation_max_m")
        d = sc.set_state("closed")
        hulls = {}
        for bname, b in idx.bodies.items():
            geoms = [g for g in idx.geom_ids if m.geom_bodyid[g] == b]
            vis = {g for g in geoms if is_visual(m, g)}
            cg = {g for g in geoms if is_collision(m, g)}
            target = f"{obj.name}/{bname}"
            if not vis or not cg or vis == cg:
                res.append(V("COL-02", target, "pass", LEVEL, threshold=lim,
                             measure={"deviation_m": 0.0, "note": "collision and visual geometry are the same geoms" if vis == cg else "no pair to compare"}))
                continue
            measure = collider_deviation(m, d, vis, cg, col, ctx.th("COL-02", "surface_probe_m"), hulls)
            if measure is None:
                res.append(V("COL-02", target, "n/a", LEVEL, reason="link colliders enclosed by the object"))
                continue
            res.append(V("COL-02", target, "pass" if measure["deviation_m"] <= lim else "fail", LEVEL,
                         threshold=lim, measure=measure))
        return res
    out += guarded("COL-02", obj.name, LEVEL, col02)

    def col06():
        if not handles:
            return [V("COL-06", obj.name, "unknown", LEVEL, reason="no geom or body tagged handle in the sidecar")]
        lim = ctx.th("COL-06", "handle_gap_min_m")
        d = sc.set_state("closed")
        # The surface behind a handle is the front it is mounted on (same body first), never every other geom:
        # the handle's own posts and mounts touch it by construction.
        fronts = [g for g in _role_geoms(obj, idx, "front") if is_collision(m, g) and g not in handles]
        groups = {}
        for g in handles:
            groups.setdefault(int(m.geom_bodyid[g]), []).append(g)
        res = []
        for b, geoms in groups.items():
            target = f"{obj.name}/{m.body(b).name[len(idx.prefix):]}"
            behind = [h for h in fronts if int(m.geom_bodyid[h]) == b] or fronts
            if not behind:
                res.append(V("COL-06", target, "unknown", LEVEL, threshold=lim,
                             reason="no collision geom tagged front behind the handle in the sidecar"))
                continue
            gap = max(min(mujoco.mj_geomDistance(m, d, g, h, 0.1, None) for h in behind) for g in geoms)
            res.append(V("COL-06", target, "pass" if gap >= lim else "fail", LEVEL, threshold=lim,
                         measure={"gap_m": round(float(gap), 4), "behind": sorted(m.geom(h).name[len(idx.prefix):] for h in behind)}))
        return res
    out += guarded("COL-06", obj.name, LEVEL, col06)

    out += guarded("ART-01", obj.name, LEVEL, lambda: joints_match_parts(obj, om))
    joint_detail = {}
    rest = _rest_drift(ctx, sc, obj)
    for j in om.joints:
        target = f"{obj.name}/{j['name']}"
        moving, _ = idx.subtree_geoms(j["body"])
        moving_col = [g for g in moving if is_collision(m, g)]
        part = [g for g in moving_col if g not in handles] or [g for g in moving if g not in handles]
        jid = idx.joints[j["name"]]
        hinge = j["type"] == HINGE
        handle = [g for g in moving if g in handles]
        out += guarded("ART-03a", target, LEVEL, lambda: _art03(ctx, sc, j, jid, part, target, handle) if hinge else
                       [V("ART-03a", target, "n/a", LEVEL, reason="slide joint")])
        out += guarded("ART-04", target, LEVEL, lambda: [V("ART-04", target, "n/a", LEVEL, reason="hinge joint")] if hinge else
                       _art04(ctx, sc, obj, idx, j, jid, moving, target))
        out += guarded("ART-05a", target, LEVEL, lambda: _art05(ctx, sc, obj, idx, moving, carcass, target))
        if not j["limited"]:  # an unlimited hinge (spindle, wheel, fan) is valid; an unlimited slide is not
            for item in RANGE_ITEMS:
                out.append(V(item, target, "n/a", LEVEL, reason=UNLIMITED_HINGE) if hinge else
                           V(item, target, "fail", LEVEL, reason="slide joint has no range"))
        else:
            sweep = _sweep(ctx, sc, obj, j, moving_col, scan)
            from ars.agent_workflows_verified.checks.seams import seam_report
            advice = seam_report(om, j)
            if advice:
                sweep["verdicts"][0]["report"] = advice
            joint_detail[j["name"]] = sweep
            out += sweep.pop("verdicts")
            rows = guarded("ART-08", target, LEVEL, lambda: _art08(ctx, sc, obj, j, jid, part, carcass, target))
            rows = rows if len(rows) == 2 else rows + [{**rows[0], "id": "ART-08b"}]  # one unknown row: a missing threshold
            local = {m.geom(g).name[len(idx.prefix):] for g in moving} | {j["body"]}
            if not {obj.role_of(n) for n in local} & {"door", "drawer"}:  # ART-08 judges door and drawer parts only
                rows = [V("ART-08", target, "n/a", LEVEL, reason="not a door or drawer part") if r["id"] == "ART-08" else r
                        for r in rows]
            out += rows
        out += _art10(ctx, j, target, rest)
        out += guarded("ART-17", target, LEVEL, lambda: _clearance(ctx, sc, obj, j, moving_col, target))
    if not om.joints:
        out += [V(item, obj.name, "n/a", LEVEL, reason=NO_JOINT)
                for item in ("ART-03a", "ART-04", "ART-05a", *RANGE_ITEMS, "ART-10a", "ART-17")]
    detail["joints"] = joint_detail
    return out, detail


def joints_match_parts(obj, om):
    """ART-01 (static): every joint the sidecar `openings` lists (observed moving) is a hinge or slide of the object
    model, and no part the sidecar `parts` tags `fixed` (a body, or a geom's body) carries a joint."""
    sm = om.model
    openings = (obj.sidecar or {}).get("openings") or {}
    fixed = sorted(obj.names_with_role("fixed"))
    if not openings and not fixed:
        return [V("ART-01", obj.name, "n/a", LEVEL, reason="the sidecar lists no openings and tags no part fixed")]
    moving = {j["name"] for j in om.joints}
    problems = [f"opening {name!r} is not a hinge or slide joint of the model" for name in sorted(openings) if name not in moving]
    bodies = {sm.body(b).name: b for b in range(sm.nbody)}
    geoms = {sm.geom(g).name: int(sm.geom_bodyid[g]) for g in range(sm.ngeom)}
    for name in fixed:
        body = bodies.get(name, geoms.get(name))
        if body is None:
            problems.append(f"fixed part {name!r} is no body or geom of the model")
            continue
        joints = [sm.joint(j).name for j in range(sm.njnt) if sm.jnt_bodyid[j] == body]
        if joints:
            problems.append(f"fixed part {name!r} carries joints {joints}")
    return [V("ART-01", obj.name, "fail" if problems else "pass", LEVEL,
              measure={"openings": sorted(openings)[:20], "fixed_parts": fixed[:20], "problems": problems[:10]},
              reason="; ".join(problems[:4]) or None)]


def _art03(ctx, sc, j, jid, part, target, handle=()):
    lim = ctx.th("ART-03", "axis_to_edge_max_m")
    m, d = sc.m, sc.set_state("closed")
    b = m.jnt_bodyid[jid]
    R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
    local = (_verts(m, d, part) - p) @ R
    lo, hi = local.min(0), local.max(0)
    u = m.jnt_axis[jid] / np.linalg.norm(m.jnt_axis[jid])
    anchor = m.jnt_pos[jid]
    k = int(np.argmax(np.abs(u)))
    a, c = [i for i in range(3) if i != k]
    best = None
    for va in (lo[a], hi[a]):
        for vc in (lo[c], hi[c]):
            ends = []
            for vk in (lo[k], hi[k]):
                x = np.zeros(3)
                x[k], x[a], x[c] = vk, va, vc
                r = x - anchor
                ends.append(float(np.linalg.norm(r - np.dot(r, u) * u)))
            best = max(ends) if best is None else min(best, max(ends))
    measure, problems = {"axis_to_edge_m": round(best, 4)}, []
    if best > lim:
        problems.append(f"hinge axis {best:.4f} m from the nearest parallel edge")
    if len(handle):
        # The handle sits on the side away from the hinge: the axis is farther from the handle box centre than half
        # the part's extent from the axis (the opposite edge is at the full extent).
        def off_axis(points):
            r = points - anchor
            return np.linalg.norm(r - np.outer(r @ u, u), axis=1)
        hv = (_verts(m, d, handle) - p) @ R
        to_handle = float(off_axis(((hv.min(0) + hv.max(0)) / 2)[None])[0])
        extent = float(off_axis(local).max())
        measure.update(axis_to_handle_m=round(to_handle, 4), axis_to_opposite_edge_m=round(extent, 4))
        if to_handle <= extent / 2:
            problems.append("the hinge is on the handle side of the part")
    return [V("ART-03a", target, "fail" if problems else "pass", LEVEL, threshold=lim, measure=measure,
              reason="; ".join(problems) or None)]


def _front_normal(m, d, g):
    k = int(np.argmin(m.geom_size[g][:3]))
    return d.geom_xmat[g].reshape(3, 3)[:, k]


def _art04(ctx, sc, obj, idx, j, jid, moving, target):
    lim = ctx.th("ART-04", "angle_max_deg")
    fronts = _role_geoms(obj, idx, "front", set(moving))
    if not fronts:
        return [V("ART-04", target, "unknown", LEVEL, reason="no geom tagged front in this drawer")]
    m, d = sc.m, sc.set_state("closed")
    axis = d.xmat[m.jnt_bodyid[jid]].reshape(3, 3) @ m.jnt_axis[jid]
    axis /= np.linalg.norm(axis)
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(axis, _front_normal(m, d, fronts[0]))))))))
    return [V("ART-04", target, "pass" if angle <= lim else "fail", LEVEL, threshold=lim, measure={"angle_deg": round(angle, 3)})]


def _art05(ctx, sc, obj, idx, moving, carcass, target):
    flush_lim, gap_lim = ctx.th("ART-05", "flush_max_m"), ctx.th("ART-05", "gap_max_m")
    m, d = sc.m, sc.set_state("closed")
    fronts = _role_geoms(obj, idx, "front", set(moving))
    if not fronts or not carcass:
        return [V("ART-05a", target, "unknown", LEVEL, reason="needs geoms tagged front (in this part) and carcass")]
    fv, cv = _verts(m, d, fronts), _verts(m, d, carcass)
    n = _front_normal(m, d, fronts[0])
    if np.dot(n, fv.mean(0) - cv.mean(0)) < 0:
        n = -n
    plane = float((cv @ n).max())
    outer, inner = float((fv @ n).max()), float((fv @ n).min())
    flush = min(abs(outer - plane), abs(inner - plane))
    u = np.cross(n, [0, 0, 1.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0, 0])
    v = np.cross(n, u)

    def rect(pts):
        return np.array([(pts @ u).min(), (pts @ u).max(), (pts @ v).min(), (pts @ v).max()])
    mine = rect(fv)
    others = [rect(_verts(m, d, [g])) for g in _role_geoms(obj, idx, "front") if g not in fronts]
    outline = rect(cv)
    gaps = {}
    for side, (lo_i, hi_i, sign, ax_lo, ax_hi) in {"+u": (1, 0, 1, 2, 3), "-u": (0, 1, -1, 2, 3),
                                                     "+v": (3, 2, 1, 0, 1), "-v": (2, 3, -1, 0, 1)}.items():
        edge = mine[lo_i]
        cands = []
        for r in others:
            overlap = min(mine[ax_hi], r[ax_hi]) - max(mine[ax_lo], r[ax_lo])
            centre_dir = ((r[0] + r[1]) / 2 - (mine[0] + mine[1]) / 2) if side in ("+u", "-u") else ((r[2] + r[3]) / 2 - (mine[2] + mine[3]) / 2)
            if overlap > 0 and centre_dir * sign > 0:
                cands.append(sign * (r[hi_i] - edge))
        gaps[side] = round(float(min(cands) if cands else sign * (outline[lo_i] - edge)), 4)
    ok = flush <= flush_lim and all(abs(g) <= gap_lim for g in gaps.values())
    return [V("ART-05a", target, "pass" if ok else "fail", LEVEL, threshold={"flush_max_m": flush_lim, "gap_max_m": gap_lim},
              measure={"flush_m": round(flush, 4), "gaps_m": gaps})]


def _sweep(ctx, sc, obj, j, moving_col, scan):
    target = f"{obj.name}/{j['name']}"
    verdicts = []
    try:
        n6, lim6 = ctx.th("ART-06", "poses"), ctx.th("ART-06", "penetration_max_m")
        n7, margin = ctx.th("ART-07", "poses"), ctx.th("ART-07", "region_margin_m")
        max_pts, lim7 = ctx.th("ART-07", "max_scan_vertices"), ctx.th("ART-07", "penetration_max_m")
    except Missing as exc:
        return {"verdicts": [V(i, target, "unknown", LEVEL, reason=str(exc)) for i in ("ART-06", "ART-07")]}
    m, idx = sc.m, sc.idx[obj.name]
    moving = set(moving_col)
    own = set(idx.geom_ids) - moving
    foreign = {g for n, i in sc.idx.items() if n != obj.name for g in i.geom_ids}
    lo, hi = j["range"]
    d = sc.set_state("closed")
    region = _verts(m, d, idx.geom_ids)  # this object's closed-state region
    rlo, rhi = region.min(0) - margin, region.max(0) + margin
    self_pen, other_pen, swept, poses = 0.0, 0.0, [], []
    for combo in ("closed", "open"):
        for q in np.linspace(lo, hi, int(max(n6, n7))):
            d = sc.set_state(combo, {j["name"]: q}, owner=obj.name)
            for a, b, p in penetrations(m, d):
                if (a in moving) != (b in moving):
                    other = b if a in moving else a
                    if other in own:
                        self_pen = max(self_pen, p)
                    elif other in foreign:
                        other_pen = max(other_pen, p)
            poses.append((combo, float(q), {g: (d.geom_xpos[g].copy(), d.geom_xmat[g].copy()) for g in moving}))
            swept.append(_verts(m, d, sorted(moving)))
    verdicts.append(V("ART-06", target, "pass" if self_pen <= lim6 else "fail", LEVEL,
                      threshold={"poses": n6, "penetration_max_m": lim6}, measure={"max_self_penetration_m": round(self_pen, 5)}))
    hits = None
    if scan is not None and swept:
        allsw = np.concatenate(swept)
        slo, shi = allsw.min(0), allsw.max(0)
        cand = scan[np.all((scan >= slo) & (scan <= shi), axis=1)]
        cand = cand[~np.all((cand >= rlo) & (cand <= rhi), axis=1)]
        hit = np.zeros(len(cand), bool)
        hulls = {}
        if len(cand):
            for _, _, frames in poses:
                for g, (xpos, xmat) in frames.items():
                    d.geom_xpos[g], d.geom_xmat[g] = xpos, xmat
                    eq = None
                    if int(m.geom_type[g]) == G.mjGEOM_MESH:
                        mid = int(m.geom_dataid[g])
                        eq = hulls.get(mid)
                        if eq is None:
                            eq = hulls[mid] = _hull_equations(m, g)
                    hit |= inside_geom(m, d, g, cand, hull_eq=eq)
        hits = int(hit.sum())
    pen_ok = other_pen <= lim7
    if hits is None:
        verdict, reason = ("fail", None) if not pen_ok else ("unknown", "scan not available")
    else:
        verdict, reason = ("pass" if hits <= max_pts and pen_ok else "fail"), None
    verdicts.append(V("ART-07", target, verdict, LEVEL, reason=reason,
                      threshold={"poses": n7, "max_scan_vertices": max_pts, "region_margin_m": margin, "penetration_max_m": lim7},
                      measure={"scan_vertices_in_sweep": hits, "max_penetration_other_objects_m": round(other_pen, 5),
                               "other_objects": len(sc.idx) - 1}))
    return {"verdicts": verdicts, "self_penetration_m": self_pen, "scan_hits": hits}


def _clearance(ctx, sc, obj, j, moving_col, target):
    """ART-17, report only: the joint at `poses` values over its range (a hinge that is unlimited or spans a full
    turn: one turn from its closed value), the object's other joints closed, other objects at rest; the closest colliding
    pairs of its moving collision geoms and other objects' collision geoms (mj_geomDistance; no dynamics)."""
    n, lim = ctx.th("ART-17", "poses"), ctx.th("ART-17", "clearance_min_m")
    if not j["limited"] and j["type"] != HINGE:
        return [V("ART-17", target, "n/a", LEVEL, reason="slide joint has no range")]
    m = sc.m
    others = [g for name, i in sc.idx.items() if name != obj.name for g in i.geom_ids if is_collision(m, g)]
    pairs = [(g, h) for g in moving_col for h in others
             if m.geom_contype[g] & m.geom_conaffinity[h] or m.geom_contype[h] & m.geom_conaffinity[g]]
    turn = j["type"] == HINGE and (not j["limited"] or j["range"][1] - j["range"][0] >= 2 * np.pi)
    values = j["closed"] + np.linspace(0, 2 * np.pi, int(n), endpoint=False) if turn else np.linspace(*j["range"], int(n))
    start = sc.set_state("closed")
    rest = {pair: float(mujoco.mj_geomDistance(m, start, *pair, lim, None)) for pair in pairs}
    closest = {}
    for q in values:
        d = sc.set_state("closed", {j["name"]: q}, owner=obj.name)
        for g, h in pairs:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[h]) - m.geom_rbound[g] - m.geom_rbound[h] >= lim:
                continue
            gap = float(mujoco.mj_geomDistance(m, d, g, h, lim, None))
            if gap < lim and gap < closest.get((g, h), (np.inf,))[0]:
                closest[(g, h)] = (gap, float(q))
    found = sorted(closest.items(), key=lambda item: item[1][0])
    rows = [{"moving": m.geom(g).name, "other": m.geom(h).name, "min_m": round(gap, 5), "at": round(q, 5),
             "start_m": round(min(rest[(g, h)], lim), 5)} for (g, h), (gap, q) in found[:5]]
    row = V("ART-17", target, "fail" if found else "pass", LEVEL, threshold={"poses": int(n), "clearance_min_m": lim},
            measure={"min_clearance_m": rows[0]["min_m"] if rows else None, "pairs": rows, "checked_pairs": len(pairs),
                     "close_pairs": len(found)},
            reason="moving parts within clearance of other objects: " + "; ".join(
                f"{r['moving']} / {r['other']} {r['min_m'] * 1e3:.1f} mm at {r['at']:g}" for r in rows) if found else None)
    return [dict(row, report_only=True) if found else row]


def _within(value, bounds):
    return bounds[0] - BOUND_TOL <= value <= bounds[1] + BOUND_TOL


def _art08(ctx, sc, obj, j, jid, part, carcass, target):
    """ART-08 (hint, door and drawer parts): the range is a typical furniture one. ART-08b: a slide part still overlaps its carcass at
    full travel."""
    lo, hi = j["range"]
    span = hi - lo
    m = sc.m
    if j["type"] == HINGE:
        rng = ctx.th("ART-08", "hinge_range_deg")
        deg = float(np.degrees(span))
        return [V("ART-08", target, "pass" if _within(deg, rng) else "fail", LEVEL, threshold={"hinge_range_deg": rng},
                  measure={"range_deg": round(deg, 2)}),
                V("ART-08b", target, "n/a", LEVEL, reason="hinge joint")]
    frac_rng, min_ov = ctx.th("ART-08", "slide_travel_frac"), ctx.th("ART-08", "min_overlap_frac")
    d = sc.set_state("closed")
    axis = d.xmat[m.jnt_bodyid[jid]].reshape(3, 3) @ m.jnt_axis[jid]
    axis /= np.linalg.norm(axis)
    pv = _verts(m, d, part) @ axis
    depth = float(pv.max() - pv.min())
    frac = span / depth if depth > 0 else float("inf")
    measure = {"travel_m": round(span, 4), "depth_m": round(depth, 4), "travel_frac": round(frac, 3)}
    out = [V("ART-08", target, "pass" if _within(frac, frac_rng) else "fail", LEVEL, threshold={"slide_travel_frac": frac_rng},
             measure=measure)]
    if not carcass:
        return out + [V("ART-08b", target, "unknown", LEVEL, measure=measure,
                        reason="no geom tagged carcass: attachment overlap not measured")]
    d = sc.set_state("closed", {j["name"]: j["open"]}, owner=obj.name)
    pv, cv = _verts(m, d, part) @ axis, _verts(m, d, carcass) @ axis
    overlap = float(min(pv.max(), cv.max()) - max(pv.min(), cv.min()))
    return out + [V("ART-08b", target, "pass" if overlap >= min_ov * depth else "fail", LEVEL,
                    threshold={"min_overlap_frac": min_ov}, measure={**measure, "overlap_at_max_m": round(overlap, 4)})]


def _rest_drift(ctx, sc, obj):
    try:
        secs = ctx.th("ART-10", "rest_s")
    except Missing as exc:
        return {"error": str(exc)}
    m = sc.m
    d = sc.set_state("closed")
    om, idx = sc.oms[obj.name], sc.idx[obj.name]
    adr = {j["name"]: m.jnt_qposadr[idx.joints[j["name"]]] for j in om.joints}
    q0 = {k: float(d.qpos[a]) for k, a in adr.items()}
    drift = {k: 0.0 for k in adr}
    nan = False
    for _ in range(int(round(secs / m.opt.timestep))):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            nan = True
            break
        for k, a in adr.items():
            drift[k] = max(drift[k], abs(float(d.qpos[a]) - q0[k]))
    return {"drift": drift, "nan": nan, "rest_s": secs}


def _art10(ctx, j, target, rest):
    if "error" in rest:
        return [V("ART-10a", target, "unknown", LEVEL, reason=rest["error"])]
    try:
        lim_m, lim_deg = ctx.th("ART-10", "slide_drift_max_m"), ctx.th("ART-10", "hinge_drift_max_deg")
    except Missing as exc:
        return [V("ART-10a", target, "unknown", LEVEL, reason=str(exc))]
    drift = rest["drift"][j["name"]]
    value, lim = (float(np.degrees(drift)), lim_deg) if j["type"] == HINGE else (drift, lim_m)
    measure = {"rest_drift": round(value, 5), "unit": "deg" if j["type"] == HINGE else "m", "nan": rest["nan"]}
    return [V("ART-10a", target, "fail" if rest["nan"] or value >= lim else "pass", LEVEL, threshold=lim, measure=measure)]


def _couplings(ctx):
    """The scene behaviour sidecar's constraints (scene field `behavior`: path or inline object), or ()."""
    from ars.base.contracts.scene.behavior import ObjectBehavior
    from ars.base.contracts.scene.repo import resolve_reference
    value = ctx.scene.get("behavior")
    if value is None:
        return ObjectBehavior()
    if isinstance(value, str):
        from ars.agent_workflows_verified.scene_tools.workspace import load_json
        value = load_json(resolve_reference(ctx.ws.scene_json.parent, value))
    return ObjectBehavior.from_dict({"constraints": value.get("constraints", [])})


def backdrive_checks(ctx):
    """ART-15: every coupling of a hinge and a slide (handwheel, crank, lead screw, rack) moves its slide only when
    the hinge turns. Pushing the driven body or the driver's body along the slide axis with push_n for push_s may move
    the slide at most travel_max_m unless the coupling is a screw declared self_locking false. ART-15b (information):
    a drive_torque_nm torque on the driver moves it at least drive_travel_min_m. Plain MuJoCo, objects only, contacts off, the
    sidecar's couplings and screw friction compiled as ARS does (ars.world.physics.effects.common.scene_rules.behavior.build_behavior); welds, connects
    and behaviour script forces (clamps, latches, springs) are not applied."""
    from ars.base.contracts.scene.behavior import HOLD_SOLIMP
    from ars.agent_workflows_verified.checks.model import world_spec
    keys = ("push_n", "push_s", "travel_max_m", "drive_torque_nm", "drive_travel_min_m")
    th = {k: ctx.th("ART-15", k) for k in keys}
    behavior = _couplings(ctx)
    rows = [c for c in behavior.constraints if c.type in ("joint", "screw", "gear")]
    spec = world_spec(ctx, ground=False)
    for c in rows:
        j1, j2, poly = c.coupling()
        if spec.joint(j1) is not None and spec.joint(j2) is not None:
            e = spec.add_equality(name=c.id, type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                                  name1=j1, name2=j2, active=c.active)
            e.data = np.concatenate([poly, np.zeros(7)])  # mjNEQDATA 12 (MuJoCo 3.17+)
            if c.solref:
                e.solref = list(c.solref)
    for name, force in behavior.joint_friction().items():
        if (j := spec.joint(name)) is not None:
            j.frictionloss = max(j.frictionloss, force)
            j.solimp_friction = list(HOLD_SOLIMP)
    m = spec.compile()
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.opt.timestep = 1.0 / (float(ctx.scene.get("control_hz", 50)) * float(ctx.scene.get("substeps", 4)))
    oms = {o.name: ObjectModel(o) for o in ctx.objects}
    idxs = {o.name: WorldIndex(m, o) for o in ctx.objects}
    jid = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)

    def trial(driven, body, force=None, torque=None):
        d = mujoco.MjData(m)
        for name, om in oms.items():
            idxs[name].set_state(d, om, om.state("closed"))
        mujoco.mj_forward(m, d)
        adr, travel = m.jnt_qposadr[driven], 0.0
        q0 = float(d.qpos[adr])
        for _ in range(int(round(th["push_s"] / m.opt.timestep))):
            d.xfrc_applied[:] = 0
            d.xfrc_applied[body] = np.concatenate([force if force is not None else np.zeros(3), torque if torque is not None else np.zeros(3)])
            mujoco.mj_step(m, d)
            travel = max(travel, abs(float(d.qpos[adr]) - q0))
        return travel

    def axis(j):
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        a = d.xmat[m.jnt_bodyid[j]].reshape(3, 3) @ m.jnt_axis[j]
        return a / np.linalg.norm(a)

    out, seen = [], set()
    for c in rows:
        j1, j2, _ = c.coupling()
        ids = {n: jid(n) for n in (j1, j2)}
        kinds = {n: int(m.jnt_type[i]) if i >= 0 else None for n, i in ids.items()}
        hinge = next((n for n in (j1, j2) if kinds[n] == HINGE), None)
        slide = next((n for n in (j1, j2) if kinds[n] == SLIDE), None)
        driver, driven = (c.driver, c.driven) if c.type in ("screw", "gear") else (hinge, slide)
        target = driven or j1
        seen.add(target.split("/", 1)[0])
        skip = (("unknown", f"coupling {c.id}: joint not found among the scene objects") if None in kinds.values() else
                ("n/a", f"coupling {c.id} is not a hinge-to-slide drive") if hinge is None or slide is None else
                ("n/a", f"coupling {c.id} starts inactive (a clutch)") if not c.active else None)
        if skip:
            out += [V(i, target, skip[0], LEVEL, reason=skip[1]) for i in ("ART-15", "ART-15b")]
            continue
        js, jh = ids[driven], ids[driver]
        u, w = axis(js), axis(jh)
        bodies = {"driven": int(m.jnt_bodyid[js]), "driver": int(m.jnt_bodyid[jh])}
        push = {f"{part} {m.body(b).name} {'+' if s > 0 else '-'}": trial(js, b, force=s * th["push_n"] * u)
                for part, b in bodies.items() for s in (1, -1)}
        drive = max(trial(js, bodies["driver"], torque=s * th["drive_torque_nm"] * w) for s in (1, -1))
        backdrivable = c.type in ("screw", "gear") and not c.self_locking
        moved = {k: v for k, v in push.items() if v > th["travel_max_m"]}
        measure = {"coupling": c.id, "type": c.type, "driver": driver, "driven": driven,
                   "push_travel_mm": {k: round(v * 1e3, 3) for k, v in push.items()}, "drive_travel_mm": round(drive * 1e3, 3),
                   "declared_back_drivable": backdrivable, "script_forces": "not applied"}
        pushed = None
        if moved and not backdrivable:
            pushed = (f"pushing with {th['push_n']} N for {th['push_s']} s moves {driven} up to {max(moved.values()) * 1e3:.1f} mm "
                      f"({', '.join(moved)}): the drive is back-drivable. Declare it as a screw coupling (type screw: driver, "
                      "driven, lead m/rev, self_locking, hold_force N) so the slide holds axial loads; a rack and pinion that "
                      "really back-drives is type gear (ratio = pinion radius m/rad) with its slide friction. A handwheel mounted on the part it "
                      "drives passes every push on the wheel into that part: only the drive's hold force stops it")
        stiff = None
        if drive < th["drive_travel_min_m"]:
            stiff = (f"turning {driver} with {th['drive_torque_nm']} N m moves {driven} only {drive * 1e3:.2f} mm: the "
                     "drive may be too stiff to turn (a screw needs about hold_force x lead / 2 pi plus the wheel's friction); "
                     "lower hold_force or check the lead if the real one turns by hand")
        out.append(V("ART-15", target, "fail" if pushed else "pass", LEVEL, measure=measure, threshold=th, reason=pushed))
        out.append(V("ART-15b", target, "fail" if stiff else "pass", LEVEL, measure=measure, threshold=th, reason=stiff))
    for obj in ctx.objects:
        if obj.name not in seen:
            out += [V(i, obj.name, "n/a", LEVEL, reason="no hinge-to-slide coupling in the behaviour sidecar") for i in ("ART-15", "ART-15b")]
    return out


def run(ctx):
    started = time.monotonic()
    if not ctx.objects:
        verdicts = [V(i, "scene", "unknown", LEVEL, reason="scene has no objects yet") for i in ("PHY-01", "PHY-02a", "PHY-11")]
        return write_module(ctx, "mj", verdicts, {}, started), verdicts
    sc = Scene(ctx)
    verdicts = guarded("PHY-01", "scene", LEVEL, lambda: scene_checks(ctx, sc))
    scan = None
    try:
        scan = scan_vertices(ctx)
    except Exception:  # ART-07 then reports the scan part as unknown
        scan = None
    details = {}
    out = (scope.of(ctx) or {}).get("out", {})
    for obj in ctx.objects:
        if obj.name in out:  # every per-object mj item is scoped; the scorecard writes their n/a
            continue
        v, d = object_checks(ctx, sc, obj, scan)
        verdicts += v
        details[obj.name] = d
    rows = guarded("ART-15", "scene", LEVEL, lambda: backdrive_checks(ctx))
    if [v["target"] for v in rows] == ["scene"]:  # a missing threshold or a checker error: unknown on every object
        rows = [{**rows[0], "id": i, "target": obj.name} for obj in ctx.objects for i in ("ART-15", "ART-15b")]
    verdicts += [v for v in rows if v["target"].split("/", 1)[0] not in out]
    from ars.agent_workflows_verified.checks.mechanisms import mechanism_checks
    rows = guarded("ART-16", "scene", LEVEL, lambda: mechanism_checks(ctx))
    if [v["target"] for v in rows] == ["scene"]:
        rows = [{**rows[0], "target": obj.name} for obj in ctx.objects]
    verdicts += [v for v in rows if v["target"].split("/", 1)[0] not in out]
    return write_module(ctx, "mj", verdicts, details, started), verdicts


__all__ = ["run", "worst", "SLIDE"]
