"""Hard checks of a sensor pack against its own `sensor.json` (rows in the `parts.checks` format).

- `collision.enabled`: at least one collision geom, and every non-visual geom collides (no pass-through sensor);
- `collision.covers_visual`: every visual vertex lies inside some collision hull, at most COVER_TOLERANCE_M outside;
- `mass.consistency`: |model mass - sensor.json mass| <= max(5 %, 2 g), principal moments satisfy the triangle rule;
- `optical.frame_consistency`: each `optical_<stream>` site matches sensor.json within 0.5 mm and 0.1 degree, and every
  rendered stream looks along the same side of the body as the others (+Z optical within 90 degrees of the mean).
"""
from pathlib import Path
import json
import numpy as np
from ars.base.contracts.robots.sensor import RENDERED, validate_sensor_spec
from ars.world.robots.parts.checks import _row
from ars.world.robots.parts.sensors.pack import VISUAL_GROUP

COVER_TOLERANCE_M = 1e-3
MASS_RELATIVE, MASS_ABSOLUTE_KG = .05, .002
FRAME_POSITION_M, FRAME_ANGLE_DEG = 5e-4, .1


def _hull_planes(vertices):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(vertices)
    return hull.equations  # n.x + d <= 0 inside, unit normals


def _mesh_vertices(mj_model, mesh_id):
    start, count = mj_model.mesh_vertadr[mesh_id], mj_model.mesh_vertnum[mesh_id]
    return np.asarray(mj_model.mesh_vert[start:start + count], dtype=float)


def _geom_vertices(mj_model, data, geom):
    """World-frame vertices of a mesh geom (MuJoCo recentres meshes; geom_xpos/xmat undo that)."""
    local = _mesh_vertices(mj_model, mj_model.geom_dataid[geom])
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _quat_angle_deg(a_wxyz, b_wxyz):
    dot = abs(float(np.dot(a_wxyz, b_wxyz)))
    return float(np.degrees(2 * np.arccos(min(1., dot))))


def pack_checks(pack):
    """Rows for one sensor pack directory; `refusal(rows)` from parts.checks turns failures into an error."""
    import mujoco
    pack = Path(pack)
    spec = validate_sensor_spec(json.loads((pack / 'sensor.json').read_text(encoding='utf-8')))
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    mj_model = mujoco.MjModel.from_xml_path(str(pack / manifest['entry']))
    data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data)
    rows = []
    visual = [g for g in range(mj_model.ngeom) if mj_model.geom_group[g] == VISUAL_GROUP]
    collision = [g for g in range(mj_model.ngeom) if g not in visual]
    silent = [g for g in collision if not (mj_model.geom_contype[g] or mj_model.geom_conaffinity[g])]
    rows.append(_row('collision.enabled', len(collision) - len(silent), 'geoms', '>=1 and no disabled collision geom',
                     bool(collision) and not silent, 'derived', 'count(non-visual geoms with contype|conaffinity)'))
    # Coverage: worst signed distance of a visual vertex to its best hull (<=0 inside).
    worst = 0.
    if visual and collision:
        planes = [_hull_planes(_geom_vertices(mj_model, data, g)) for g in collision if mj_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        for g in visual:
            points = _geom_vertices(mj_model, data, g)
            best = np.full(len(points), np.inf)
            for eq in planes:
                best = np.minimum(best, (points @ eq[:, :3].T + eq[:, 3]).max(axis=1))
            worst = max(worst, float(best.max()))
        rows.append(_row('collision.covers_visual', worst * 1e3, 'mm', COVER_TOLERANCE_M * 1e3, worst <= COVER_TOLERANCE_M,
                         'derived', 'max over visual vertices of min over hulls of max plane distance'))
    rated = float(spec['body']['mass_kg']['value'])
    mass = float(mj_model.body_mass[1:].sum())
    allowed = max(MASS_RELATIVE * rated, MASS_ABSOLUTE_KG)
    moments = np.sort(mj_model.body_inertia[1])
    triangle = bool(moments[0] + moments[1] >= moments[2] * (1 - 1e-9) and moments.min() > 0)
    rows.append(_row('mass.consistency', abs(mass - rated), 'kg', allowed, abs(mass - rated) <= allowed and triangle,
                     spec['body']['mass_kg']['level'], '|sum(body_mass) - sensor.json mass_kg|; principal moments obey the triangle rule'))
    forward = []
    for name, stream in spec['streams'].items():
        site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, stream['site'])
        frame = stream['frame']['value']
        if site < 0:
            rows.append(_row(f'optical.frame_consistency.{name}', None, 'mm', FRAME_POSITION_M * 1e3, False, 'derived', 'site missing'))
            continue
        want_q = np.array([frame['quaternion'][3], *frame['quaternion'][:3]])
        have_q = mj_model.site_quat[site] if mj_model.site_bodyid[site] == 1 else None
        # Sites live on the single body whose origin is the mount: compare in body coordinates.
        offset = float(np.linalg.norm(mj_model.site_pos[site] - np.asarray(frame['position']))) if have_q is not None else np.inf
        angle = _quat_angle_deg(have_q, want_q) if have_q is not None else 180.
        rows.append(_row(f'optical.frame_consistency.{name}', offset * 1e3, 'mm', f'{FRAME_POSITION_M * 1e3} mm, {FRAME_ANGLE_DEG} deg',
                         offset <= FRAME_POSITION_M and angle <= FRAME_ANGLE_DEG, stream['frame']['level'],
                         f'|site_pos - frame.position| (angle {angle:.4f} deg)'))
        if stream['kind'] in RENDERED:
            forward.append(data.site_xmat[site].reshape(3, 3)[:, 2])
    if forward:
        mean = np.mean(forward, axis=0)
        spread = max(float(np.degrees(np.arccos(np.clip(np.dot(f, mean) / np.linalg.norm(mean), -1, 1)))) for f in forward)
        rows.append(_row('optical.axes_agree', spread, 'deg', 90., spread < 90., 'derived',
                         'max angle between a rendered stream +Z and the mean +Z'))
    return {'tags': ['structure'], 'pack': str(pack), 'rows': rows, 'contract': 'PASS' if all(r['passed'] for r in rows) else 'FAIL'}
