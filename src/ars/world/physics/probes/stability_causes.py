"""Placement evidence from native contact and pose snapshots."""
import mujoco as mj
import numpy as np


def body_name(model, body, names):
    return names.get(body) or (model.body(body).name if body else 'floor') or f'body {body}'


def bounds(model, data, geoms):
    centre, half = np.split(model.geom_aabb[geoms], 2, axis=1)
    rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
    centre = data.geom_xpos[geoms] + (rot @ centre[..., None]).squeeze(-1)
    radius = (abs(rot) @ half[..., None]).squeeze(-1)
    return (centre-radius).min(axis=0), (centre+radius).max(axis=0)


def below(model, data, body):
    """First geom below the root collider footprint, excluding the root itself."""
    geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == model.body_rootid[body]) &
                           ((model.geom_contype | model.geom_conaffinity) != 0))
    point = data.xipos[body].copy()
    if len(geoms):
        point[2] = bounds(model, data, geoms)[0][2] - 1e-5
    hit = np.array([-1], dtype=np.int32)
    mj.mj_ray(model, data, point, np.array([0., 0., -1.]), None, 1, body, hit)
    return int(hit[0])


def support_id(model, geom):
    root = model.body_rootid[model.geom_bodyid[geom]]
    return -1-int(geom) if not root and model.geom_type[geom] != mj.mjtGeom.mjGEOM_PLANE else root


def round_body(model, body):
    geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == model.body_rootid[body]) &
                           ((model.geom_contype | model.geom_conaffinity) != 0))
    return len(geoms) == 1 and model.geom_type[geoms[0]] == mj.mjtGeom.mjGEOM_SPHERE


def outside_base(points, centre):
    # A separating line through a contact vertex puts all contacts on one side.
    offsets = points - centre
    if np.linalg.norm(offsets, axis=1).min() <= .001:
        return False
    angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    return np.diff(np.r_[angles, angles[0] + 2*np.pi]).max() > np.pi + 1e-6


def placement(model, start, data, body, frame, names, penetration):
    name = lambda b: body_name(model, b, names)
    if frame:
        link = name(frame)
        return f'held object slips from {link}.'
    def geom_name(geom):
        owner = model.geom_bodyid[geom]
        if owner or model.geom_type[geom] == mj.mjtGeom.mjGEOM_PLANE:
            return name(owner)
        return names.get(-1-int(geom)) or model.geom(geom).name or 'floor'

    root = model.body_rootid[body]
    contact = start.contact
    pair = model.geom_bodyid[contact.geom]
    inside = model.body_rootid[pair] == root
    rows = np.flatnonzero(inside.sum(axis=1) == 1)
    sides = inside[rows, 1].astype(int)
    others = pair[rows, 1-sides]
    if len(rows):
        i = np.argmin(contact.dist[rows])
        depth = -contact.dist[rows[i]]
        if depth >= penetration:
            support = geom_name(contact.geom[rows[i], 1-sides[i]])
            return f'starts interpenetrating {support} by {depth*1000:.1f} mm.'
    vertical = contact.frame[rows, 2] * (2*sides-1)
    touching = contact.dist[rows] <= contact.includemargin[rows]
    upward = touching & (vertical > .5)
    if not upward.any():
        upward = touching & (vertical >= -.5)
    geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
    solid = (model.geom_contype[geoms] | model.geom_conaffinity[geoms]) != 0
    if not upward.any():
        hit = below(model, start, body)
        return f'no supporting contact above {geom_name(hit)}.' if hit >= 0 else 'nothing under it.'
    candidates, counts = np.unique(others[upward], return_counts=True)
    support_id = candidates[np.argmax(counts)]
    j = np.flatnonzero(upward & (others == support_id))[0]
    support = geom_name(contact.geom[rows[j], 1-sides[j]])
    if (np.linalg.norm(data.xpos[support_id]-start.xpos[support_id]) > .001 or
            abs(data.xquat[support_id] @ start.xquat[support_id]) < np.cos(np.deg2rad(.5))):
        return f'resting on {support}, which moves.'
    if solid.any() and (~solid).any():
        lo, hi = bounds(model, start, geoms[solid])
        vlo, vhi = bounds(model, start, geoms[~solid])
        if np.any((hi-lo) < .5*(vhi-vlo)):
            return f'collider is narrower than the visual on {support}.'
    if (contact.friction[rows[upward], :2].max() < .01 and
            np.linalg.norm(data.xpos[body, :2]-start.xpos[body, :2]) >= .003):
        return f'little sliding friction on {support}.'
    points = contact.pos[rows[upward], :2]
    if outside_base(points, start.subtree_com[root, :2]) or outside_base(points, data.subtree_com[root, :2]):
        return f'centre of mass leaves its contact base on {support}.'
    return f'unstable contact on {support}.'


def nonfinite(model, data, names, start):
    for values, addresses in ((data.qpos, model.jnt_qposadr), (data.qvel, model.jnt_dofadr),
                              (data.qacc, model.jnt_dofadr)):
        bad = np.flatnonzero(~np.isfinite(values))
        if len(bad):
            joint = np.searchsorted(addresses, bad[0], side='right')-1
            body = model.jnt_bodyid[joint]
            break
    else:
        bad = np.flatnonzero(~(np.isfinite(data.xpos).all(axis=1) & np.isfinite(data.xquat).all(axis=1)))
        if len(bad):
            body = bad[0]
        else:
            for warning, addresses in ((mj.mjtWarning.mjWARN_BADQPOS, model.jnt_qposadr),
                                       (mj.mjtWarning.mjWARN_BADQVEL, model.jnt_dofadr),
                                       (mj.mjtWarning.mjWARN_BADQACC, model.jnt_dofadr)):
                if data.warning[warning].number:
                    index = data.warning[warning].lastinfo
                    body = model.jnt_bodyid[np.searchsorted(addresses, index, side='right')-1]
                    break
            else:
                actuator = data.warning[mj.mjtWarning.mjWARN_BADCTRL].lastinfo
                return f'Actuator {model.actuator(actuator).name or actuator} has non-finite control.'
    name = body_name(model, body, names)
    cause = 'possibly an unconstrained joint or invalid initial state.'
    for a, b, dist in zip(*model.geom_bodyid[start.contact.geom].T, start.contact.dist):
        if body not in (a, b):
            continue
        other = b if body == a else a
        support = body_name(model, other, names)
        if dist < -.001:
            cause = f'deep initial penetration with {support}.'
            break
        masses = model.body_mass[[a, b]]
        if masses.min() > 0 and masses.max() > 1000*masses.min():
            cause = f'extreme mass ratio with {support}.'
    return f'{name} has a non-finite pose or velocity: {cause}'
