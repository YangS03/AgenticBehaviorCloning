"""Reachable-static check (PHY-04, a hint): flag reachable movable objects left static or merged into static clusters.

No rubric item blocks sealing (rubric v2). Uses only scene geometry, robot pack semantics and compiled MJCFs — no
hardcoded asset, robot, or joint names. Its limits are rubric thresholds (thresholds.json PHY-04), read per run.
"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from ars.base.contracts.scene.repo import resolve_reference
from ars.agent_workflows_verified.checks.common import V
from ars.agent_workflows_verified.checks.model import FREE, G, is_collision, load_spec

# The PHY-04 thresholds (thresholds.json PHY-04, key = lower-case name); _configure sets them from the run's rubric.
MOVABLE_MAX_EXTENT_M = 0.80
CLUSTER_GAP_M = 0.02
REACH_MARGIN_M = 0.15
DEFAULT_ARM_REACH_M = 1.05
MAX_REACH_Z_M = 1.65
BFS_CELL_M = 0.05
BFS_CLEARANCE_M = 0.25
BFS_OBSTACLE_MIN_Z_M = 0.12
BFS_OBSTACLE_MAX_Z_M = 1.40
BFS_MAX_SPAN_M = 25.0
LIMITS = ("MOVABLE_MAX_EXTENT_M", "CLUSTER_GAP_M", "REACH_MARGIN_M", "DEFAULT_ARM_REACH_M", "MAX_REACH_Z_M", "BFS_CELL_M",
          "BFS_CLEARANCE_M", "BFS_OBSTACLE_MIN_Z_M", "BFS_OBSTACLE_MAX_Z_M", "BFS_MAX_SPAN_M")


def _configure(ctx):
    """Set the module limits from the rubric thresholds (PHY-04.<lower-case name>); a missing key raises Missing."""
    for name in LIMITS:
        globals()[name] = float(ctx.th("PHY-04", name.lower()))
FURNITURE_ROLES = frozenset({"carcass", "door", "drawer", "shelf"})


def _quat_xyzw_to_mat(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _geom_world_aabb(m, d, gid, obj_pos, obj_rot):
    """Conservative world-space (lo, hi) AABB for collision geom `gid` placed at (obj_pos, obj_rot)."""
    import mujoco
    gtype = int(m.geom_type[gid])
    if gtype == int(G.mjGEOM_PLANE):
        return None
    if gtype == int(G.mjGEOM_MESH):
        mid = int(m.geom_dataid[gid])
        if mid >= 0:
            vadr, vnum = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[vadr:vadr + vnum]
            if len(verts):
                grot = d.geom_xmat[gid].reshape(3, 3)
                gpos = d.geom_xpos[gid]
                pts = (verts @ grot.T + gpos) @ obj_rot.T + obj_pos
                return pts.min(axis=0), pts.max(axis=0)
    size = np.asarray(m.geom_size[gid], dtype=float)
    if gtype == int(G.mjGEOM_BOX):
        half = size[:3]
    elif gtype == int(G.mjGEOM_SPHERE):
        half = np.array([size[0], size[0], size[0]], dtype=float)
    elif gtype in (int(G.mjGEOM_CYLINDER), int(G.mjGEOM_CAPSULE)):
        hz = size[1] + (size[0] if gtype == int(G.mjGEOM_CAPSULE) else 0.0)
        half = np.array([size[0], size[0], hz], dtype=float)
    elif gtype == int(G.mjGEOM_ELLIPSOID):
        half = size[:3]
    else:
        r = float(m.geom_rbound[gid]) or float(np.linalg.norm(size))
        half = np.array([r, r, r], dtype=float)
    grot = obj_rot @ d.geom_xmat[gid].reshape(3, 3)
    center = obj_rot @ d.geom_xpos[gid] + obj_pos
    ext = np.abs(grot) @ half
    return center - ext, center + ext


def _connected_components(aabbs, gap=None):
    """Group geom AABBs whose boxes overlap within `gap` (default CLUSTER_GAP_M); returns list of combined (lo, hi) per
    component."""
    gap = CLUSTER_GAP_M if gap is None else gap
    n = len(aabbs)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        lo_i, hi_i = aabbs[i]
        for j in range(i + 1, n):
            lo_j, hi_j = aabbs[j]
            if np.all(lo_i - gap <= hi_j) and np.all(lo_j - gap <= hi_i):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups = {}
    for i in range(n):
        r = find(i)
        lo, hi = aabbs[i]
        if r not in groups:
            groups[r] = [lo.copy(), hi.copy()]
        else:
            groups[r][0] = np.minimum(groups[r][0], lo)
            groups[r][1] = np.maximum(groups[r][1], hi)
    return [(lo, hi) for lo, hi in groups.values()]


def _robot_profile(root, robot):
    """Read mobile flag and arm reach from a scene robot's pack semantics and MJCF."""
    import mujoco
    pos = np.asarray(robot.get("position") or [0.0, 0.0, 0.0], dtype=float)
    mobile = False
    reach = DEFAULT_ARM_REACH_M
    try:
        pack = resolve_reference(root, robot["pack"])
        manifest = json.loads(pack.read_text(encoding="utf-8"))
        sem_rel = manifest.get("semantics")
        semantics = json.loads((pack.parent / sem_rel).read_text(encoding="utf-8")) if sem_rel and (pack.parent / sem_rel).is_file() else {}
        base_info = semantics.get("base")
        if isinstance(base_info, dict) and base_info.get("kind") not in (None, "fixed"):
            mobile = True
        src_root = resolve_reference(root, robot.get("source_root", "."))
        entry = src_root / manifest["entry"]
        if entry.is_file():
            m = load_spec(entry).compile()
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            if not mobile:
                for j in range(m.njnt):
                    if int(m.jnt_type[j]) == FREE:
                        mobile = True
                        break
            if m.nbody > 1:
                xy = d.xpos[1:, :2]
                max_r = float(np.linalg.norm(xy, axis=1).max())
                if max_r > 0.25:
                    reach = min(1.25, max(0.85, max_r + REACH_MARGIN_M))
    except Exception:
        pass
    return dict(name=robot.get("name", "robot"), pos=pos, mobile=mobile, reach=reach)


def _xy_dist_point_to_aabb(pts_xy, lo_xy, hi_xy):
    """Euclidean distance from each point in `pts_xy` (N, 2) to the 2D AABB [lo_xy, hi_xy]."""
    dx = np.maximum(np.maximum(lo_xy[0] - pts_xy[:, 0], 0.0), pts_xy[:, 0] - hi_xy[0])
    dy = np.maximum(np.maximum(lo_xy[1] - pts_xy[:, 1], 0.0), pts_xy[:, 1] - hi_xy[1])
    return np.hypot(dx, dy)


def _reach(reach_clouds, lo, hi):
    reach_mode = None
    min_dist = math.inf
    for r, cloud, mode in reach_clouds:
        if float(lo[2]) > float(r["pos"][2]) + MAX_REACH_Z_M:
            continue
        dmin = float(_xy_dist_point_to_aabb(cloud, lo[:2], hi[:2]).min())
        if dmin < min_dist:
            min_dist = dmin
        if dmin <= r["reach"]:
            reach_mode = mode
            break
    return reach_mode, min_dist


def _mobile_bfs_cells(robot_pos, obstacle_aabbs, scene_lo_xy, scene_hi_xy):
    """2D occupancy-grid BFS (0.05 m cell, 0.25 m clearance) returning reachable (x, y) cell centers."""
    rx, ry, rz = float(robot_pos[0]), float(robot_pos[1]), float(robot_pos[2])
    half = BFS_MAX_SPAN_M * 0.5
    x0 = max(float(scene_lo_xy[0]) - 0.5, rx - half)
    y0 = max(float(scene_lo_xy[1]) - 0.5, ry - half)
    x1 = min(float(scene_hi_xy[0]) + 0.5, rx + half)
    y1 = min(float(scene_hi_xy[1]) + 0.5, ry + half)
    nx = max(1, int(math.ceil((x1 - x0) / BFS_CELL_M)) + 1)
    ny = max(1, int(math.ceil((y1 - y0) / BFS_CELL_M)) + 1)
    blocked = np.zeros((nx, ny), dtype=bool)
    for lo, hi in obstacle_aabbs:
        if float(lo[2]) >= rz + BFS_OBSTACLE_MAX_Z_M or float(hi[2]) <= rz + BFS_OBSTACLE_MIN_Z_M:
            continue
        ix0 = max(0, int(math.floor((float(lo[0]) - BFS_CLEARANCE_M - x0) / BFS_CELL_M)))
        ix1 = min(nx - 1, int(math.ceil((float(hi[0]) + BFS_CLEARANCE_M - x0) / BFS_CELL_M)))
        iy0 = max(0, int(math.floor((float(lo[1]) - BFS_CLEARANCE_M - y0) / BFS_CELL_M)))
        iy1 = min(ny - 1, int(math.ceil((float(hi[1]) + BFS_CLEARANCE_M - y0) / BFS_CELL_M)))
        if ix0 <= ix1 and iy0 <= iy1:
            blocked[ix0:ix1 + 1, iy0:iy1 + 1] = True
    sx = min(nx - 1, max(0, int(round((rx - x0) / BFS_CELL_M))))
    sy = min(ny - 1, max(0, int(round((ry - y0) / BFS_CELL_M))))
    # Keep robot start neighborhood passable in case a nearby prop or stand slightly touches the clearance disk.
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ix, iy = sx + dx, sy + dy
            if 0 <= ix < nx and 0 <= iy < ny:
                blocked[ix, iy] = False
    visited = np.zeros((nx, ny), dtype=bool)
    visited[sx, sy] = True
    q = deque([(sx, sy)])
    cells = []
    while q:
        ix, iy = q.popleft()
        cells.append((x0 + ix * BFS_CELL_M, y0 + iy * BFS_CELL_M))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx_, ny_ = ix + dx, iy + dy
            if 0 <= nx_ < nx and 0 <= ny_ < ny and not visited[nx_, ny_] and not blocked[nx_, ny_]:
                visited[nx_, ny_] = True
                q.append((nx_, ny_))
    return np.asarray(cells, dtype=float) if cells else np.array([[rx, ry]], dtype=float)


def _deformable_names(scene):
    names = set()
    for key in ("cloths", "softs"):
        for row in scene.get(key) or ():
            if isinstance(row, dict) and row.get("name"):
                names.add(row["name"])
    uipc = scene.get("cloth_uipc")
    if isinstance(uipc, dict):
        for key in ("cloths", "films"):
            for row in uipc.get(key) or ():
                if isinstance(row, dict) and row.get("name"):
                    names.add(row["name"])
    return names


def check_reachable_static(ctx):
    """PHY-04 (advice-only): flag reachable movable objects that are static/fixed-base or merged into static clusters."""
    import mujoco
    _configure(ctx)
    scene = ctx.scene
    robots_raw = scene.get("robots") or []
    if not robots_raw:
        return [V("PHY-04", obj.name, "n/a", "model", reason="no robots in scene to determine reachability")
                for obj in ctx.objects]

    robots = [_robot_profile(ctx.ws.root, r) for r in robots_raw]
    deformables = _deformable_names(scene)

    # Objects named as `support` by any other object's sidecar count as furniture/supports.
    supports = set()
    for obj in ctx.objects:
        side = obj.sidecar or {}
        sup = side.get("support")
        for s in (sup if isinstance(sup, list) else [sup]):
            if isinstance(s, str) and s and s != obj.name:
                supports.add(s)

    info = {}
    models = {}
    all_aabbs = []
    for obj in ctx.objects:
        try:
            m = load_spec(obj.entry).compile()
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
        except Exception as exc:
            info[obj.name] = dict(error=f"{type(exc).__name__}: {exc}")
            continue
        obj_pos = np.asarray(obj.position or [0.0, 0.0, 0.0], dtype=float)
        obj_rot = _quat_xyzw_to_mat(obj.quaternion or [0.0, 0.0, 0.0, 1.0])
        boxes = {}
        for g in range(m.ngeom):
            if is_collision(m, g):
                box = _geom_world_aabb(m, d, g, obj_pos, obj_rot)
                if box is not None:
                    boxes[g] = box
        col_aabbs = list(boxes.values())
        if boxes and obj.name not in deformables:
            models[obj.name] = m, d, boxes
        has_free = any(int(m.jnt_type[j]) == FREE for j in range(m.njnt))
        if col_aabbs:
            lo = np.min([b[0] for b in col_aabbs], axis=0)
            hi = np.max([b[1] for b in col_aabbs], axis=0)
            ext = hi - lo
            max_ext = float(ext.max())
            comps = _connected_components(col_aabbs)
            small_comps = [c for c in comps if float((c[1] - c[0]).max()) <= MOVABLE_MAX_EXTENT_M]
            all_aabbs.extend(col_aabbs)
        else:
            lo = hi = None
            max_ext = 0.0
            comps, small_comps = [], []
        info[obj.name] = dict(has_collision=bool(col_aabbs), has_free=has_free, nv=int(m.nv),
                              lo=lo, hi=hi, max_extent_m=round(max_ext, 4),
                              components=len(comps), small_components=len(small_comps))

    # Build reachability surfaces per robot (fixed point or mobile 2D BFS cell cloud).
    if all_aabbs:
        scene_lo_xy = np.min([b[0][:2] for b in all_aabbs], axis=0)
        scene_hi_xy = np.max([b[1][:2] for b in all_aabbs], axis=0)
    else:
        pts = np.asarray([r["pos"][:2] for r in robots], dtype=float)
        scene_lo_xy, scene_hi_xy = pts.min(axis=0), pts.max(axis=0)

    reach_clouds = []
    for r in robots:
        if r["mobile"]:
            cells = _mobile_bfs_cells(r["pos"], all_aabbs, scene_lo_xy, scene_hi_xy)
            reach_clouds.append((r, cells, "mobile_bfs"))
        else:
            reach_clouds.append((r, np.asarray([r["pos"][:2]], dtype=float), "fixed"))

    out = []
    for obj in ctx.objects:
        row = info[obj.name]
        if "error" in row:
            out.append(V("PHY-04", obj.name, "unknown", "model", reason=row["error"]))
            continue
        if obj.name in deformables or not row["has_collision"]:
            out.append(V("PHY-04", obj.name, "n/a", "model",
                         reason="deformable" if obj.name in deformables else "visual_only (no collision geoms)"))
            continue
        if row["has_free"]:
            out.append(V("PHY-04", obj.name, "pass", "model",
                         measure={"has_free_joint": True, "nv": row["nv"], "max_extent_m": row["max_extent_m"]}))
            continue
        side = obj.sidecar or {}
        static_reason = side.get("static_reason")
        if isinstance(static_reason, str) and static_reason.strip():
            out.append(V("PHY-04", obj.name, "pass", "model",
                         measure={"has_free_joint": False, "static_reason": static_reason.strip()}))
            continue

        lo, hi = row["lo"], row["hi"]
        reach_mode, min_dist = _reach(reach_clouds, lo, hi)
        reachable = reach_mode is not None

        parts = side.get("parts") if isinstance(side.get("parts"), dict) else {}
        is_furniture = any(role in FURNITURE_ROLES for role in parts.values()) or obj.name in supports
        static_cluster = (row["nv"] == 0 and not is_furniture and row["small_components"] >= 2)
        movable_size = row["max_extent_m"] <= MOVABLE_MAX_EXTENT_M and not is_furniture
        measure = {
            "reachable": reachable,
            "reach_mode": reach_mode,
            "distance_m": round(min_dist, 3) if math.isfinite(min_dist) else None,
            "max_extent_m": row["max_extent_m"],
            "nv": row["nv"],
            "has_free_joint": False,
            "static_cluster": static_cluster,
            "components": row["components"],
        }
        if not reachable:
            out.append(V("PHY-04", obj.name, "pass", "model", measure=measure, reason="outside robot reach"))
        elif static_cluster:
            out.append(V("PHY-04", obj.name, "fail", "model", measure=measure,
                         reason=f"advice: reachable static cluster of {row['small_components']} separate movable shapes without static_reason; split into free bodies or add static_reason"))
        elif movable_size:
            kind = "static (nv=0)" if row["nv"] == 0 else "fixed-base articulated"
            out.append(V("PHY-04", obj.name, "fail", "model", measure=measure,
                         reason=f"advice: reachable movable object is {kind} without static_reason; make free: true or add static_reason"))
        else:
            out.append(V("PHY-04", obj.name, "pass", "model", measure=measure, reason="structure/furniture/support"))

    from ars.agent_workflows_verified.checks.collision_advice import link_reports

    def reachable_link(lo, hi):
        return _reach(reach_clouds, lo, hi)[0] is not None

    for verdict in out:
        name = verdict["target"]
        if name in models:
            reports = link_reports(ctx, name, *models.pop(name), reachable_link)
            if reports:
                verdict["report"] = "Advice only: " + "; ".join(reports)
    return out
