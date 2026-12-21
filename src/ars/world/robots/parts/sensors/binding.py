"""Collision checks of a sensor bound on a robot body, on the composed MuJoCo model.

Distances use `mj_geomDistance`, not the contact list: MuJoCo never collides geoms of one weld group, and a
jointless sensor welded to a hand would hide every hit against that hand. The mount pair (sensor geoms vs the
target body's own geoms) is excluded; every other collision geom of the model is checked.

Hard rows (any failure refuses the binding):
- `sensor.collision_enabled`: every sensor collision geom can collide with the robot's collision geoms (bitmasks);
- `sensor.home_clearance`: minimum signed distance at the home keyframe >= 0;
- `sensor.end_effector_sweep`: every actuator whose joints sit below the target body (the end effectors sharing the
  link) driven over its ctrlrange in SWEEP_STEPS steps, one at a time and all together at both ends, contacts off,
  each posture settled by simulation until the end-effector joints come to rest (SETTLE_S to SETTLE_MAX_S), so
  coupled and slow (damped) mechanisms reach the commanded posture as built;
- `sensor.wrist_sweep`: the last WRIST_JOINTS hinge/slide joints above the target body over their used range in
  SWEEP_STEPS steps (one at a time, rest at home). The used range is the request's `joint_ranges[joint]` (the range a
  recording, replay or plan drives, clipped to the joint limits), else the joint range without its last
  END_FRACTION at each end;
- every row is evaluated at each corner of the binding `range` (and the centre).
Soft rows (reported, never refuse): `sensor.wrist_sweep_range_end`, the same sweep over the rest of the joint range
(the ends a task rarely drives); `sensor.random_pose_contact_fraction` over SAMPLES seeded joint configurations.
"""
from itertools import product
import numpy as np
from ars.base.contracts.render.lens import pixel as lens_pixel
from ars.world.robots.parts.checks import _poses, _row

SWEEP_STEPS = 20
WRIST_JOINTS = 2
END_FRACTION = .1  # share of a wrist joint range at each end that is outside the default used range
SOFT = ('sensor.wrist_sweep_range_end', 'sensor.random_pose_contact_fraction')
SETTLE_S = 0.6  # minimum simulated settling time of an end-effector posture
SETTLE_MAX_S = 10.  # cap for a mechanism that never comes to rest
SETTLE_CHECK_S = 0.1
SETTLE_TOL = 1e-5  # m or rad: at rest once no end-effector joint coordinate moves more than this per SETTLE_CHECK_S
SAMPLES = 200
DISTMAX = 0.05


def _rpy_quat(rpy_deg):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_euler('xyz', rpy_deg, degrees=True).as_quat()
    return np.array([w, x, y, z])


class BoundModel:
    """Composed model with the sensor geoms of binding `name` and the geoms they are checked against."""

    def __init__(self, xml, name, body):
        import mujoco
        self.mujoco = mujoco
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml))
        self.mj_data = mujoco.MjData(self.mj_model)
        m = self.mj_model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or '' for b in range(m.nbody)]
        self.target = names.index(body) if body in names else None
        if self.target is None:
            raise ValueError(f'unknown body {body}')
        self.mount = names.index(name + '__mount')
        sensor_bodies = {b for b in range(m.nbody) if names[b].startswith(name + '__')}
        collide = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        self.sensor = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sensor_bodies and collide(g)]
        self.silent = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sensor_bodies and not collide(g) and m.geom_group[g] != 2]
        self.others = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in sensor_bodies and m.geom_bodyid[g] != self.target
                       and m.geom_bodyid[g] != 0 and collide(g)]
        self.base_pos = m.body_pos[self.mount].copy()
        self.base_quat = m.body_quat[self.mount].copy()
        self.geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom_{g}' for g in range(m.ngeom)]
        self.body_names = names

    def pose(self, offset):
        """Move the sensor by `offset` = (x, y, z, roll, pitch, yaw) in the binding frame (m, deg)."""
        m = self.mj_model
        m.body_pos[self.mount] = self.base_pos + self._rot(self.base_quat) @ np.asarray(offset[:3])
        q = np.empty(4)
        self.mujoco.mju_mulQuat(q, self.base_quat, _rpy_quat(offset[3:]))
        m.body_quat[self.mount] = q

    @staticmethod
    def _rot(quat):
        from scipy.spatial.transform import Rotation
        return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()

    def clearance(self, qpos):
        """Minimum signed distance (m) between sensor geoms and the other geoms, with the closest pair."""
        mj, m, d = self.mujoco, self.mj_model, self.mj_data
        d.qpos[:] = qpos
        mj.mj_kinematics(m, d)
        best, pair = DISTMAX, None
        fromto = np.zeros(6)
        for g1 in self.sensor:
            p1, r1 = d.geom_xpos[g1], m.geom_rbound[g1]
            for g2 in self.others:
                if np.linalg.norm(d.geom_xpos[g2] - p1) - r1 - m.geom_rbound[g2] > best:
                    continue
                dist = mj.mj_geomDistance(m, d, g1, g2, DISTMAX, fromto)
                if dist < best:
                    best, pair = dist, (self.geom_names[g1], self.geom_names[g2], self.body_names[m.geom_bodyid[g2]])
        return best, pair


def _subtree(m, root):
    out = {root}
    for b in range(root + 1, m.nbody):
        if m.body_parentid[b] in out:
            out.add(b)
    return out


def _chain(m, body):
    chain = []
    while body > 0:
        chain.append(body)
        body = m.body_parentid[body]
    return chain


def end_effector_actuators(m, target):
    """Actuators whose transmission joints (direct, or through a tendon) lie below the target body."""
    import mujoco
    below = _subtree(m, target)
    joints_below = {j for j in range(m.njnt) if m.jnt_bodyid[j] in below}
    out = []
    for a in range(m.nu):
        kind, ident = int(m.actuator_trntype[a]), int(m.actuator_trnid[a][0])
        if kind == int(mujoco.mjtTrn.mjTRN_JOINT) and ident in joints_below:
            out.append(a)
        elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
            start, count = m.tendon_adr[ident], m.tendon_num[ident]
            if any(m.wrap_type[w] == int(mujoco.mjtWrap.mjWRAP_JOINT) and m.wrap_objid[w] in joints_below for w in range(start, start + count)):
                out.append(a)
    return out


def end_effector_qpos(m, target):
    """qpos addresses of the joints below the target body."""
    below = _subtree(m, target)
    widths = {0: 7, 1: 4, 2: 1, 3: 1}  # free, ball, slide, hinge
    return [m.jnt_qposadr[j] + k for j in range(m.njnt) if m.jnt_bodyid[j] in below for k in range(widths[int(m.jnt_type[j])])]


def _settle(bound, home_qpos, home_ctrl, ctrl, watch):
    """Joint positions after driving `ctrl` from home with contacts off (coupled mechanisms move as built), stepped
    until the `watch` qpos entries are at rest: a fixed time would stop a slow (damped) jaw part-way."""
    mj, m, d = bound.mujoco, bound.mj_model, bound.mj_data
    d.qpos[:] = home_qpos; d.qvel[:] = 0; d.act[:] = 0
    d.ctrl[:] = ctrl
    flags = m.opt.disableflags
    m.opt.disableflags = flags | int(mj.mjtDisableBit.mjDSBL_CONTACT)
    chunk = max(1, round(SETTLE_CHECK_S / m.opt.timestep))
    try:
        mj.mj_step(m, d, nstep=max(1, int(SETTLE_S / m.opt.timestep)))
        for _ in range(int(np.ceil((SETTLE_MAX_S - SETTLE_S) / SETTLE_CHECK_S))):
            last = d.qpos[watch].copy()
            mj.mj_step(m, d, nstep=chunk)
            if np.max(np.abs(d.qpos[watch] - last), initial=0.) <= SETTLE_TOL:
                break
    finally:
        m.opt.disableflags = flags
    return d.qpos.copy()


def used_range(low, high, given=None):
    """The (low, high) of a wrist joint sweep that must clear: `given` clipped to [low, high], else the range without
    END_FRACTION of it at each end."""
    if given is not None:
        a, b = sorted(float(v) for v in given)
        return max(low, a), min(high, b)
    margin = END_FRACTION * (high - low)
    return low + margin, high - margin


def postures(bound, home_key, joint_ranges=None):
    """(label, check, qpos) postures: home, end-effector actuator sweeps, wrist joint sweeps (used range, then ends)."""
    mj, m, d = bound.mujoco, bound.mj_model, bound.mj_data
    mj.mj_resetDataKeyframe(m, d, home_key)
    home_qpos, home_ctrl = d.qpos.copy(), d.ctrl.copy()
    yield 'home', 'sensor.home_clearance', home_qpos
    actuators = end_effector_actuators(m, bound.target)
    watch = end_effector_qpos(m, bound.target)
    for a in actuators:
        low, high = m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1., 1.)
        for value in np.linspace(low, high, SWEEP_STEPS):
            ctrl = home_ctrl.copy(); ctrl[a] = value
            yield f'actuator {mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a)}={value:.4g}', 'sensor.end_effector_sweep', _settle(bound, home_qpos, home_ctrl, ctrl, watch)
    if len(actuators) > 1:
        for end in (0, 1):
            ctrl = home_ctrl.copy()
            for a in actuators:
                ctrl[a] = m.actuator_ctrlrange[a][end] if m.actuator_ctrllimited[a] else (-1., 1.)[end]
            yield f'all end-effector actuators at {"min" if end == 0 else "max"}', 'sensor.end_effector_sweep', _settle(bound, home_qpos, home_ctrl, ctrl, watch)
    chain = set(_chain(m, bound.target))
    wrist = [j for j in range(m.njnt - 1, -1, -1) if m.jnt_bodyid[j] in chain
             and int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))][:WRIST_JOINTS]
    for j in wrist:
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j)
        low, high = (float(v) for v in (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)))
        used = used_range(low, high, (joint_ranges or {}).get(name))
        values = [(v, 'sensor.wrist_sweep') for v in np.linspace(*used, SWEEP_STEPS)]
        for end in ((low, used[0]), (used[1], high)):
            if end[1] - end[0] > 1e-9:
                count = max(2, int(np.ceil(SWEEP_STEPS * (end[1] - end[0]) / (high - low))) + 1)
                values += [(v, 'sensor.wrist_sweep_range_end') for v in np.linspace(*end, count)]
        for value, check in values:
            q = home_qpos.copy(); q[m.jnt_qposadr[j]] = value
            yield f'joint {name}={value:.4g} (used range {used[0]:.4g}..{used[1]:.4g})', check, q


def range_offsets(window):
    """Centre plus every corner of the binding range (x, y, z, roll, pitch, yaw)."""
    keys = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
    axes = [sorted({0., *window[k]}) if k in window else [0.] for k in keys]
    corners = [c for c in product(*[[a[0], a[-1]] if len(a) > 1 else a for a in axes])]
    centre = (0.,) * 6
    return [centre] + [c for c in corners if c != centre]


def binding_checks(xml, *, name, body, home='home', window=None, seed=0, samples=SAMPLES, joint_ranges=None):
    """Rows for binding `name` (composed on `body`) in the composed model `xml`; see the module docstring."""
    bound = BoundModel(xml, name, body)
    m = bound.mj_model
    key = next((k for k in range(m.nkey) if bound.mujoco.mj_id2name(m, bound.mujoco.mjtObj.mjOBJ_KEY, k) == home), None)
    if key is None:
        raise ValueError(f'home keyframe {home!r} missing')
    rows = []
    compatible = [g for g in bound.sensor if any((m.geom_contype[g] & m.geom_conaffinity[o]) or (m.geom_contype[o] & m.geom_conaffinity[g])
                                                 for o in bound.others)] if bound.others else bound.sensor
    rows.append(_row('sensor.collision_enabled', len(compatible), 'geoms', 'every sensor collision geom collides with the robot',
                     bool(bound.sensor) and len(compatible) == len(bound.sensor) and not bound.silent, 'derived',
                     'contype/conaffinity bitmask against the robot collision geoms'))
    worst = {}
    for offset in range_offsets(window or {}):
        bound.pose(offset)
        for label, check, qpos in postures(bound, key, joint_ranges):
            distance, pair = bound.clearance(qpos)
            if check not in worst or distance < worst[check][0]:
                worst[check] = (distance, label, pair, offset)
    bound.pose((0.,) * 6)
    for check in ('sensor.home_clearance', 'sensor.end_effector_sweep', 'sensor.wrist_sweep', 'sensor.wrist_sweep_range_end'):
        if check not in worst:
            continue
        distance, label, pair, offset = worst[check]
        where = f'worst at {label}' + (f', range offset {list(offset)}' if any(offset) else '') + (f', {pair[0]} vs {pair[1]} ({pair[2]})' if pair else '')
        soft = 'soft: ' if check in SOFT else ''
        rows.append(_row(check, distance * 1e3, 'mm', 0., distance >= 0., 'derived',
                         f'{soft}min mj_geomDistance(sensor, other collision geoms; mount body excluded), {where}'))
    hits = total = 0
    mj, d = bound.mujoco, bound.mj_data
    mj.mj_resetDataKeyframe(m, d, key)
    for qpos in _poses(m, d.qpos.copy(), seed, samples):
        total += 1
        hits += bound.clearance(qpos)[0] < 0.
    rows.append(_row('sensor.random_pose_contact_fraction', hits / total, 'fraction', None, True, 'derived',
                     f'soft: share of home, zero and {samples} seeded joint samples (seed {seed}) with sensor penetration'))
    hard = [r for r in rows if r['check'] not in SOFT]
    return {'rows': rows, 'passed': all(r['passed'] for r in hard),
            'sensor_geoms': len(bound.sensor), 'checked_against': len(bound.others)}


def _matrix(position, quaternion):
    """4x4 transform from a position and an xyzw quaternion."""
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    out[:3, 3] = position
    return out


def _pose(matrix):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    q = q if q[3] >= 0 else -q
    return [round(float(x), 9) for x in matrix[:3, 3]], [round(float(x), 9) for x in q / np.linalg.norm(q)]


def tcp_frame(prepared, semantics):
    """(body, 4x4 body -> TCP) of the robot's default TCP: semantics `tcp`, else its only or `default` TCP frame site."""
    tcp = semantics.get('tcp')
    if not tcp:
        frames = semantics.get('tcp_frames') or {}
        frame = frames.get('default') or (next(iter(frames.values())) if len(frames) == 1 else None)
        if frame is None:
            raise ValueError('the robot declares no default TCP; bind in mode any with an explicit body')
        tcp = {'site': frame['site']}
    if 'site' in tcp:
        site = next(s for s in prepared.ir.sites if s['name'] == tcp['site'])
        w, x, y, z = site['quat']
        return prepared.ir.bodies[site['bodyid']]['name'], _matrix(site['pos'], [x, y, z, w])
    return tcp['body'], _matrix(tcp['position'], tcp.get('quaternion', [0, 0, 0, 1]))


def flange_frame(prepared, pack):
    """The face the robot pack declares its end effector mounts on, as (frame, source): the provenance `mount.flange`
    of an assembled or composed pack, else its part.json `mech.flange` port that provides a mount. frame is {site} or
    {body, position?, quaternion?}. Raises ValueError naming the frames that do exist when the pack declares none."""
    import json
    from pathlib import Path
    folder = Path(pack).parent
    provenance = json.loads((folder / 'provenance.json').read_text(encoding='utf-8')) if (folder / 'provenance.json').is_file() else {}
    flange = (provenance.get('mount') or {}).get('flange', {}).get('value')
    if flange:
        return flange, 'provenance mount.flange'
    part = json.loads((folder / 'part.json').read_text(encoding='utf-8')) if (folder / 'part.json').is_file() else {}
    for port in part.get('ports', []):
        if port['kind'] == 'mech.flange' and port['direction'] == 'provides':
            frame = port.get('frame') or {}
            if 'site' not in frame and 'body' in frame and not {'position', 'quaternion'} & set(frame):
                from ars.world.robots.parts.faces import resolve
                try:
                    frame = resolve(None, prepared.ir, port)[1]['frame']
                except ValueError:
                    pass
            if 'site' in frame or 'body' in frame:
                return frame, f"part.json port {port['id']}"
    sites = sorted(s['name'] for s in prepared.ir.sites)
    raise ValueError('this robot pack declares no flange (provenance mount.flange or a part.json mech.flange port); '
                     f'use relative_to body or tcp, or mode any with one of its bodies; its sites: {sites}')


def frame_in_body(xml, frame, body, home):
    """4x4 transform body -> `frame` ({site} or {body, position?, quaternion? xyzw}) at the home keyframe."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, home)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_kinematics(m, d)
    def world(position, matrix):
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = np.asarray(matrix).reshape(3, 3), position
        return out
    if 'site' in frame:
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, frame['site'])
        if s < 0:
            raise ValueError(f"flange site {frame['site']!r} is not in the model")
        target = world(d.site_xpos[s], d.site_xmat[s])
    else:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, frame['body'])
        if b < 0:
            raise ValueError(f"flange body {frame['body']!r} is not in the model")
        target = world(d.xpos[b], d.xmat[b]) @ _matrix(frame.get('position', [0, 0, 0]), frame.get('quaternion', [0, 0, 0, 1]))
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    return np.linalg.inv(world(d.xpos[b], d.xmat[b])) @ target


def stream_frame(spec, stream=None):
    """(stream name, 4x4 mount -> optical frame) of `stream` (default: the spec's default stream)."""
    stream = stream or spec['default_stream']
    if stream not in spec['streams']:
        raise ValueError(f'unknown stream {stream!r}; streams: {sorted(spec["streams"])}')
    frame = spec['streams'][stream]['frame']['value']
    return stream, _matrix(frame['position'], frame['quaternion'])


EDGE = .02  # share of the image size within which projected geometry counts as touching an edge


def end_effector_view(m, d, site, mode, bodies, label):
    """Where the geoms of `bodies` (an end effector) land in the image of camera site `site` at the current state:
    pixel bounding box of the visible geom box corners, image share, the image edges it reaches, and one phrase."""
    width, height = mode['width'], mode['height']
    rotation, origin = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    pixels, behind = [], 0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in bodies:
            continue
        centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        corners = d.geom_xpos[g] + (signs * half + centre) @ d.geom_xmat[g].reshape(3, 3).T
        drawn = [lens_pixel(mode, p) for p in (corners - origin) @ rotation]
        behind += drawn.count(None)
        pixels.extend(p for p in drawn if p)
    inside = [(u, v) for u, v in pixels if 0 <= u <= width and 0 <= v <= height]
    if not inside:
        return dict(label=label, bbox_px=None, image_fraction=0., enters_from=[], summary=f'{label} is not in view')
    us, vs = [min(max(u, 0), width) for u, _ in pixels], [min(max(v, 0), height) for _, v in pixels]
    box = [min(us), min(vs), max(us), max(vs)]
    edges = [side for side, hit in (('top', box[1] <= EDGE * height), ('bottom', box[3] >= (1 - EDGE) * height),
                                    ('left', box[0] <= EDGE * width), ('right', box[2] >= (1 - EDGE) * width)) if hit]
    if behind and not edges:
        edges = ['behind the camera']
    share = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
    summary = (f'{label} enters from the {" and ".join(edges)}' if edges else f'{label} lies inside the image') + \
              f', covering {share:.0%} of it (box {[round(x) for x in box]} px)'
    return dict(label=label, bbox_px=[round(float(x), 1) for x in box], image_fraction=round(float(share), 3),
                enters_from=edges, summary=summary)


def view_of_tcp(xml, *, name, stream, spec, tcp, home='home', tcps=None):
    """Where the robot TCP lands in `stream`'s image (its widest renderable mode) at home: pixel, depth, inside with a 5 % margin.
    `end_effectors`: per TCP frame in `tcps` ({name: (body, 4x4)}, default the TCP), its pixel and where its end
    effector (the geoms of the TCP body and below, the sensor excluded) lies in the image (end_effector_view)."""
    import mujoco
    from ars.base.contracts.robots.sensor import MAX_SIDE, stream_lens
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, home)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_kinematics(m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f'{name}__optical_{stream}')
    body, body_tcp = tcp
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    world_tcp = d.xpos[b] + d.xmat[b].reshape(3, 3) @ body_tcp[:3, 3]
    p = d.site_xmat[site].reshape(3, 3).T @ (world_tcp - d.site_xpos[site])
    modes = [m_ for m_ in spec['streams'][stream]['modes'] if max(m_['width'], m_['height']) <= MAX_SIDE] or spec['streams'][stream]['modes']
    mode = max(modes, key=lambda m_: (m_['width'] / m_['intrinsics']['fx'], m_['width']))  # the widest view
    if lens := stream_lens(spec['streams'][stream]):
        mode = dict(mode, lens=lens)
    def pixel(p):
        drawn = lens_pixel(mode, p)
        if drawn is None:
            return None, False
        u, v = drawn
        mu, mv = .05 * mode['width'], .05 * mode['height']
        return [round(float(u), 1), round(float(v), 1)], bool(mu <= u <= mode['width'] - mu and mv <= v <= mode['height'] - mv)
    tcp_px, in_view = pixel(p)
    sensor = {i for i in range(m.nbody) if (m.body(i).name or '').startswith(name + '__')}
    effectors = []
    for label, (frame_body, frame) in (tcps or {'tcp': tcp}).items():
        fb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, frame_body)
        if fb < 0:
            continue
        point = d.site_xmat[site].reshape(3, 3).T @ (d.xpos[fb] + d.xmat[fb].reshape(3, 3) @ frame[:3, 3] - d.site_xpos[site])
        bodies = {i for i in range(m.nbody) if _below(m, i, fb)}
        effectors.append(dict(end_effector_view(m, d, site, mode, bodies - sensor, f'end effector of TCP {label}'),
                              tcp=label, tcp_px=pixel(point)[0]))
    return {'stream': stream, 'mode': [mode['width'], mode['height']], 'tcp_px': tcp_px, 'depth_m': round(float(p[2]), 4),
            'in_view': in_view, 'end_effectors': effectors}


def _below(m, body, ancestor):
    while body > 0:
        if body == ancestor:
            return True
        body = m.body_parentid[body]
    return False


def check_request(request, cache):
    """Resolve and check one binding on a robot instance with its other attachments (`ars robots bind-check`).

    request: {robot: {pack, source_root, attachments: [ModelAttachment fields]}, sensor: {pack, pack_sha256,
    source_root}, id, mode, body?, pose: {position, quaternion (xyzw), frame?, relative_to?}, stream?, range?, seed?}.
    Mode `end_effector` binds on the body of the robot's default TCP, mode `any` on `body`. `pose.frame` names the sensor
    frame the pose places: `mount` (default) or `optical` (the stream's optical frame, what a hand-eye calibration
    gives); `pose.relative_to` is `body` (default, the target body frame), `tcp` (the robot's default TCP frame) or
    `flange` (the face the pack declares its end effector mounts on, flange_frame, taken at home). `joint_ranges`
    ({joint: [low, high]}, optional) are the wrist joint ranges the task drives (binding_checks).
    Returns the resolved mount pose in the body frame with the check rows."""
    from pathlib import Path
    from ars.base.contracts.scene.robots import ModelAttachment
    from ars.world.robots.manager import RobotManager, compose_attachment
    from ars.base.contracts.robots.pack import read_manifest
    from ars.world.robots.parts.sensors.pack import read_sensor_spec
    cache = Path(cache)
    robot, sensor = request['robot'], request['sensor']
    manager = RobotManager(robot['source_root'], cache)
    managers = {robot['source_root']: manager}
    import hashlib
    prepared = manager.prepare(robot['pack'], hashlib.sha256(Path(robot['pack']).read_bytes()).hexdigest())
    _, semantics = read_manifest(robot['pack'])
    for row in robot.get('attachments', []):
        prepared = compose_attachment(manager, managers, cache, prepared, ModelAttachment(**row))
    spec = read_sensor_spec(Path(sensor['source_root']))
    stream, mount_optical = stream_frame(spec, request.get('stream'))
    given = request['pose']
    frame, relative = given.get('frame', 'mount'), given.get('relative_to', 'body')
    if frame not in ('mount', 'optical') or relative not in ('body', 'tcp', 'flange'):
        raise ValueError('pose.frame is mount or optical; pose.relative_to is body, tcp or flange')
    tcp = None
    try:
        tcp = tcp_frame(prepared, semantics)
    except ValueError:
        if request['mode'] == 'end_effector' or relative == 'tcp':
            raise
    if request['mode'] == 'end_effector':
        if request.get('body') not in (None, tcp[0]):
            raise ValueError(f'mode end_effector binds on the TCP body {tcp[0]!r}; use mode any for body {request["body"]!r}')
        body = tcp[0]
    else:
        body = request.get('body')
        if not body:
            raise ValueError('mode any needs a body')
    if not any(b['name'] == body for b in prepared.ir.bodies[1:]):
        raise ValueError(f'unknown body {body!r} on this robot')
    if relative == 'tcp' and tcp[0] != body:
        raise ValueError(f'pose relative to the TCP needs the TCP body {tcp[0]!r} as the target')
    body_mount = _matrix(given['position'], given['quaternion'])
    if relative == 'tcp':
        body_mount = tcp[1] @ body_mount
    elif relative == 'flange':
        flange, _ = flange_frame(prepared, robot['pack'])
        body_mount = frame_in_body(prepared.xml, flange, body, semantics['home']) @ body_mount
    if frame == 'optical':
        body_mount = body_mount @ np.linalg.inv(mount_optical)
    position, quaternion = _pose(body_mount)
    attachment = ModelAttachment(name=request['id'], site='', pack=sensor['pack'], pack_sha256=sensor['pack_sha256'], body=body,
                                 position=position, quaternion=quaternion, source_root=sensor['source_root'])
    composed = compose_attachment(manager, managers, cache, prepared, attachment)
    result = binding_checks(composed.xml, name=request['id'], body=body, home=semantics['home'], window=request.get('range'),
                            seed=request.get('seed', 0), joint_ranges=request.get('joint_ranges'))
    tcps = {}
    for label, row in (semantics.get('tcp_frames') or {}).items():
        site = next((s for s in prepared.ir.sites if s['name'] == row.get('site')), None)
        if site is not None:
            w, x, y, z = site['quat']
            tcps[label] = (prepared.ir.bodies[site['bodyid']]['name'], _matrix(site['pos'], [x, y, z, w]))
    view = view_of_tcp(composed.xml, name=request['id'], stream=stream, spec=spec, tcp=tcp, home=semantics['home'],
                       tcps=tcps or None) if tcp and spec['streams'][stream]['kind'] != 'lidar' else None  # a LiDAR has no image
    return dict(result, body=body, position=position, quaternion=quaternion, stream=stream, view=view)
