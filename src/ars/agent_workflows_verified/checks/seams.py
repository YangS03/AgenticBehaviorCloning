"""Advisory visual seam measurement for a passive object's limited hinges.

Which parts may show a seam comes from the object's sidecar part roles (rubric v2: no name rules): a joint whose
bodies or moving geoms carry a role in SEPARATE_ROLES is a separate part, never a seam; an object with neither part
roles nor an explicit ars_surface tag gets no seam report (n/a)."""
import re

import mujoco
import numpy as np

from ars.world.assets.mjcf.surface import SHOWN_GEOM_GROUPS, geom_world_mesh

# Nominal contact tolerance and minimum increase reported, in metres.
TOUCH = .00025
OPENING = .0005
# Sidecar part roles of separate parts: their gap at a hinge is by design.
SEPARATE_ROLES = frozenset({'door', 'drawer', 'front', 'handle', 'lid'})


def _appearance(m, g):
    material = m.geom_matid[g]
    return ('material', int(material)) if material >= 0 else tuple(m.geom_rgba[g])


def _family(m, g):
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        return re.sub(r'[_ .-]*\d+$', '', m.mesh(m.geom_dataid[g]).name)


def _visuals(m, body):
    return [g for g in np.flatnonzero(m.geom_bodyid == body)
            if m.geom_group[g] in SHOWN_GEOM_GROUPS and m.geom_rgba[g, 3] > 0]


def _surface(m):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, 'ars_surface')
    if i >= 0:
        a = m.text_adr[i]
        return m.text_data[a:a + m.text_size[i] - 1].decode()


def seam_report(om, joint):
    """Return advice only. Track touching child vertices against the parent's visual triangles at both limits."""
    m, obj = om.model, om.obj
    if joint['type'] != mujoco.mjtJoint.mjJNT_HINGE or not joint['limited']:
        return
    child = joint['body_id']
    parent = m.body_parentid[child]
    moving, fixed = _visuals(m, child), _visuals(m, parent)
    if not moving or not fixed:
        return
    names = [obj.name, joint['name'], m.body(child).name, m.body(parent).name]
    parts = (obj.sidecar or {}).get('parts') or {}
    tag = _surface(m)
    explicit = tag in ('flexible', 'one-piece')
    if tag == 'separate' or not (parts or explicit) or any(
            parts.get(n) in SEPARATE_ROLES for n in names + [m.geom(g).name for g in moving]):
        return
    pairs = []
    for a in moving:
        family = _family(m, a)
        for b in fixed:
            shared = explicit or (family and family == _family(m, b))
            if shared or _appearance(m, a) == _appearance(m, b):
                pairs.append((a, b, shared))
    if not pairs:
        return
    import trimesh
    d = mujoco.MjData(m)
    d.qpos[:] = om.closed_qpos
    mujoco.mj_forward(m, d)
    axis, anchor = d.xaxis[joint['id']].copy(), d.xanchor[joint['id']].copy()
    seams = []
    for a, b, shared in pairs:
        if np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b]) > m.geom_rbound[a]+m.geom_rbound[b]+TOUCH:
            continue
        left, right = geom_world_mesh(m, d, a), geom_world_mesh(m, d, b)
        if left is None or right is None:
            continue
        # A continuous section straddles the axis. Edge-mounted panels normally occupy just one side.
        normal = np.cross(axis, d.geom_xpos[a] - d.geom_xpos[b])
        heights = ((v - anchor) @ normal for v in (left[0], right[0]))
        if not shared and any(np.min(h) >= 0 or np.max(h) <= 0 for h in heights):
            continue
        mesh = trimesh.Trimesh(*right, process=False)
        vertices = left[0]
        near = np.linalg.norm(np.cross(vertices-anchor, axis), axis=1)
        sample = vertices[np.argsort(near)[:256]]
        _, dist, _ = mesh.nearest.on_surface(sample)
        mask = dist <= TOUCH
        if mask.sum() >= 2:
            local = (sample[mask]-d.geom_xpos[a]) @ d.geom_xmat[a].reshape(3, 3)
            seams.append((a, mesh, local, dist[mask]))
    if not seams:
        return
    best = 0.
    for q in joint['range']:
        d.qpos[joint['adr']] = q
        mujoco.mj_forward(m, d)
        for a, mesh, local, rest in seams:
            points = local @ d.geom_xmat[a].reshape(3, 3).T + d.geom_xpos[a]
            gap = float(np.max(-mesh.nearest.signed_distance(points) - rest))
            if gap > best:
                best, angle = gap, q
    if best >= OPENING:
        return (f'Visible gaps/cracks between segments when bent: visual seam opens by {best*1000:.2f} mm '
                f'at {angle:.3g} rad. For one continuous item use add_skin or segmented_strip '
                '(capability 1.1.10). Separate rigid pieces can keep their seam.')
