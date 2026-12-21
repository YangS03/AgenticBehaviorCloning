"""Cable-tie task scene (S3): YAM ABC bimanual station + table + board + comb stand + one randomised cable tie.

Frames
- Station S (= world): on the table top midway between the two arm bases, +x forward, +y to the robot's left, +z up.
- Board B: board top centre, axes parallel to S (the stand carries the per-episode pose randomisation, not the board).
- Stand K: on the board, x_K along the groove. The tie lies in the groove on its edge: x_T = x_K (head at -x, tail at
  +x), toothed-face normal n = z_T = +y_K (robot's left when the stand yaw is 0), y_T = -z_K.

The stand is a passive comb: prongs with a groove whose floor holds the strap's lower edge CLIP_H above the board;
between the prongs the strap is free on both faces, so a gripper pointing down can pinch it there. The tie only rests
in it. Nothing holds the head: the robot lifts the whole tie out and one gripper holds the head in the air while the
other threads the tail (see expert.py).

Contact only: nothing welds, pins or attaches the tie to a gripper. The robot comes from the recorded tabletop station with the task's original linear grippers (two yam-v1-linear-4310 arms, MIT gains and gravity compensation as in the pack).
The scene runs at dt 0.5 ms (D6) with the elliptic cone the S1 ratchet was validated with.
"""
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import params as P          # noqa: E402
import flex_tie as F         # noqa: E402
import tie_mjcf as T        # noqa: E402

REPO = HERE.parents[2]
STATION_DR = HERE / 'randomization.json'

BOARD_CENTER = (0.27, -0.05)     # S frame, board top centre (m)
CLIP_CENTER = (0.235, -0.08)     # nominal clip centre (= tie centre); see README: reach + joint6 yaw windows
BOARD_SIZE = (0.30, 0.24, 0.006)  # full size
CLIP_H = 0.012                   # groove floor above the board (strap lower edge)
PRONG_FROM_HEAD = (0.006, 0.075, 0.105)   # prong centres along the clip, measured from the head centre
PRONG_LEN = 0.003                # prong thickness along the groove
CHEEK_H = 0.0018                 # cheek height above the groove floor (strap is 2.3-2.7 mm tall)
CHEEK_T = 0.0015
GROOVE_CLEAR = 0.0006            # groove width = strap thickness + tooth height + this
TIE_X = 0.0                      # tie centre (head-to-tail midpoint) along the clip, nominal
ARMS = ('left', 'right')
IMPRATIO = 1.0                   # elliptic-cone friction-to-normal impedance ratio
# Pad-tie contact pair (both arms, finger pads x strap boxes and head walls). Friction (1, rubber) and condim (6) stay the pad
# class values; only the constraint impedance is tightened (see README S3 "pad friction"). CT_PADPAIR overrides; None = dynamic contacts.
PAD_PAIR = dict(solref=[0.001, 1], solimp=[0.95, 0.99, 0.0001])   # p1: friction fidelity (README S3)
# Pad x head-wall pairs (the holder pinches the head by its 3.5 x 3.7 mm side faces): PAD_PAIR with a tighter impedance
# and a larger torsional coefficient. The soft friction constraint lets the 0.03 g head creep in the pinch in proportion
# to the load, whatever the pinch force: with the PAD_PAIR values 1.05 mm/s per N along the pads and 2 deg/s per mN m
# about the closing axis; with these 0.06 mm/s per N and 0.003 deg/s per mN m (hold rig, README S3). The friction limits
# (mu 1) are unchanged; the expert reports the peak turning load on the pinch.
HEAD_PAIR = dict(solimp=[0.999, 0.9999, 0.0001], friction=[1.0, 1.0, 0.05, 0.0001, 0.0001])   # CT_HEADPAIR overrides


def lower_robot(cache):
    """Path of the lowered yam-abc-bimanual model.xml (ars robots compose-tree, cached under cache/robot)."""
    out = Path(cache) / 'robot' / 'bimanual'
    xml = out / 'yam-abc-bimanual' / 'model.xml'
    if not xml.exists():
        subprocess.run([sys.executable, '-m', 'ars', 'robots', 'compose-tree', str(HERE / 'composition.json'), '--out', str(out),
                        '--repo', str(REPO), '--source-root', str(REPO / 'third_party/mujoco_menagerie'),
                        '--cache-root', str(Path(cache) / 'compose')], check=True, stdout=subprocess.DEVNULL)
    return xml


def _place_arms(spec, lay):
    for side, flange in zip(ARMS, ('assembly_flange', 'right__assembly_flange')):
        b = spec.body(flange)
        r = lay.arm[side]
        b.pos = [r['dx'], (1 if side == 'left' else -1) * lay.spacing / 2, r['dz']]
        b.quat = _quat(r['roll'], r['pitch'], r['yaw'])


# ---------------------------------------------------------------- randomised scene parameters

@dataclass
class Layout:
    """Per-episode geometry outside the tie: station (randomization.json rows) and clip pose on the board."""
    spacing: float = 0.61
    arm: dict = field(default_factory=lambda: {a: dict(dx=0., dz=0., roll=0., pitch=0., yaw=0.) for a in ARMS})
    clip_xy: tuple = (0.0, 0.0)      # clip centre offset on the board (m)
    clip_yaw: float = 0.0            # deg
    tie_slide: float = 0.0           # tie offset along the groove (m)


def station_rows():
    import json
    return {r['id']: r for r in json.loads(STATION_DR.read_text(encoding='utf-8'))['rows']}


def sample_layout(rng, level):
    """level: None = nominal; else dict(station=fraction of the randomization.json ranges, clip_xy_m, clip_yaw_deg, slide_m)."""
    if level is None:
        return Layout()
    rows = station_rows()
    f = level.get('station', 1.0)

    def u(row):
        r = rows[row]
        mid = r['nominal']
        return mid + f * rng.uniform(r['low'] - mid, r['high'] - mid)
    arm = {a: dict(dx=u('arm_offset_x_m'), dz=u('arm_offset_z_m'), roll=u('arm_roll_pitch_deg'),
                   pitch=u('arm_roll_pitch_deg'), yaw=u('arm_yaw_deg')) for a in ARMS}
    c, y = level.get('clip_xy_m', 0.0), level.get('clip_yaw_deg', 0.0)
    return Layout(spacing=u('arm_spacing_m'), arm=arm, clip_xy=(rng.uniform(-c, c), rng.uniform(-c, c)),
                  clip_yaw=rng.uniform(-y, y), tie_slide=rng.uniform(-1, 1) * level.get('slide_m', 0.0))


# ---------------------------------------------------------------- build

def _quat(roll, pitch, yaw):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.radians([roll, pitch, yaw]), 'XYZ')
    return q


def _clip(spec, p, lay, cls, head):
    """Static comb stand on the board; returns its body. The head (K frame, yaw 0) sits at x [xh - L/2, xh + L/2]
    past the first prong, free on all sides."""
    bx, by = CLIP_CENTER
    yaw = math.radians(lay.clip_yaw)
    clip = spec.worldbody.add_body(name='clip', pos=[bx + lay.clip_xy[0], by + lay.clip_xy[1], BOARD_SIZE[2]],
                                   quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    groove = p['strap_thickness'] + p['tooth_height'] + GROOVE_CLEAR
    xh = head_x(p, lay, head)
    col = [.85, .55, .15, 1]
    for i, dx in enumerate(PRONG_FROM_HEAD):
        x = xh + dx
        half = groove / 2 + CHEEK_T
        clip.add_geom(name=f'prong{i}', default=cls, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, 0, CLIP_H / 2],
                      size=[PRONG_LEN / 2, half, CLIP_H / 2], rgba=col)
        for s in (1, -1):
            clip.add_geom(name=f'cheek{i}{"l" if s > 0 else "r"}', default=cls, type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=[x, s * (groove / 2 + CHEEK_T / 2), CLIP_H + CHEEK_H / 2],
                          size=[PRONG_LEN / 2, CHEEK_T / 2, CHEEK_H / 2], rgba=col)
    return clip


def head_x(p, lay, head):
    """Head centre along the clip (K frame x)."""
    return TIE_X + lay.tie_slide - p['strap_length'] / 2 + head['length'] / 2


def build(p, lay=None, o=T.Options(), robot_xml=None, cache=None):
    """(MjSpec, info) of the full scene for tie parameters p (params.sample) and a Layout."""
    lay = lay or Layout()
    robot_xml = robot_xml or lower_robot(cache)
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.modelname = 'cable-tie-bimanual'
    spec.option.timestep = o.dt
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = float(os.environ.get('CT_IMPRATIO', IMPRATIO))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    # station geometry (randomization.json): arm base flanges
    _place_arms(spec, lay)

    # tie (generated MJCF, own default classes, degrees) attached through a spec of its own
    tie_xml, _ = T.tie_mjcf(p, o)
    tspec = mujoco.MjSpec.from_string(tie_xml)
    cls = 'head'   # board / clip / table share the head class: layer 1 + teeth (conaffinity 3), tie contact params
    bx, by = BOARD_CENTER
    spec.worldbody.add_body(name='table')
    tf = spec.worldbody.add_frame()
    tf.attach_body(tspec.body('tie'), '', '')
    # environment geoms in the tie's 'head' class (contact parameters of the S1 validation)
    table = spec.body('table')
    table.add_geom(name='table', default=spec.find_default(cls), type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.35, 0, -0.01], size=[0.45, 0.6, 0.01], rgba=[.55, .55, .58, 1])
    table.add_geom(name='board', default=spec.find_default(cls), type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[bx, by, BOARD_SIZE[2] / 2], size=[s / 2 for s in BOARD_SIZE], rgba=[.62, .5, .38, 1])
    d = T.head_dims(p, o)
    _clip(spec, p, lay, spec.find_default(cls), d)
    pair = PAD_PAIR if os.environ.get('CT_PADPAIR') is None else json.loads(os.environ['CT_PADPAIR'])
    if pair:
        _pad_pairs(spec, pair)
    for a in ARMS:
        for body in ('arm', 'link_1'):
            spec.add_exclude(bodyname1='table', bodyname2=f'{a}__{body}')

    # tie pose: in the groove on its edge, head at -x
    tie = spec.body('tie')
    yaw = math.radians(lay.clip_yaw)
    x_k = head_x(p, lay, d)
    z_k = CLIP_H + p['strap_width'] / 2 + 2e-5
    cx, cy = CLIP_CENTER[0] + lay.clip_xy[0], CLIP_CENTER[1] + lay.clip_xy[1]
    tie.pos = [cx + math.cos(yaw) * x_k, cy + math.sin(yaw) * x_k, BOARD_SIZE[2] + z_k]
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qx = np.array([math.sqrt(.5), -math.sqrt(.5), 0, 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, qx)
    tie.quat = q
    return spec, dict(head=d, p=p, layout=lay, options=o)


HEAD_WALLS = ('h_floor', 'h_left', 'h_right', 'h_roof_in', 'h_roof_out')   # the holding gripper pinches the head's side faces


def _pad_pairs(spec, c):
    """Explicit pad x strap-box and pad x head-wall contact pairs (replace the dynamic contacts of those geom pairs).
    c: dict(solref=[tc, dr], solimp=[dmin, dmax, width], solreffriction=[tc, dr] or None, condim, friction)."""
    straps = [g.name for g in spec.geoms if g.name.startswith('tie_s') and g.name[5:].isdigit()]
    head = HEAD_PAIR if os.environ.get('CT_HEADPAIR') is None else json.loads(os.environ['CT_HEADPAIR'])
    for a in ARMS:
        for f in ('left', 'right'):
            pad = spec.geom(f'{a}__{f}_pad')
            for g, k in [(g, c) for g in straps] + [(g, dict(c, **head)) for g in HEAD_WALLS]:
                pr = spec.add_pair(geomname1=pad.name, geomname2=g, condim=int(k.get('condim', pad.condim)))
                pr.friction = k.get('friction', [pad.friction[0], pad.friction[0], pad.friction[1], pad.friction[2], pad.friction[2]])
                pr.solref = k['solref']
                pr.solimp = list(k['solimp']) + [0.5, 2][:5 - len(k['solimp'])]
                if k.get('solreffriction'):
                    pr.solreffriction = k['solreffriction']


TIE_FLAT_HEAD = (0.26, 0.0)      # flex task: head centre on the table (m); the strap points along +x


def build_flex(p, lay=None, o=F.FlexOptions(), robot_xml=None, cache=None):
    """(MjSpec, info) of the hand-held task with the flex tie (flex_tie.py) lying flat on the table: no board, no stand.
    lay.clip_xy / clip_yaw place the tie; the station rows place the arms."""
    lay = lay or Layout()
    robot_xml = Path(robot_xml or lower_robot(cache)).resolve()
    d = F.head_slot(p, o)[1]
    yaw = math.radians(lay.clip_yaw)
    pos = (TIE_FLAT_HEAD[0] + lay.clip_xy[0], TIE_FLAT_HEAD[1] + lay.clip_xy[1], d['depth'] / 2 + 1e-4)
    tie, tinfo = F.tie_xml(p, o, pos=pos, yaw=yaw)
    spec = mujoco.MjSpec.from_string(f'<mujoco model="cable-tie-bimanual-flex"><include file="{robot_xml}"/>{F.defaults(p)}'
                                     f'<worldbody>{tie}</worldbody></mujoco>')
    spec.option.timestep = o.dt
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = o.impratio
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    _place_arms(spec, lay)
    table = spec.worldbody.add_body(name='table')
    table.add_geom(name='table', default=spec.find_default('head'), type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.35, 0, -0.01], size=[0.45, 0.6, 0.01], rgba=[.55, .55, .58, 1])
    for a in ARMS:
        for body in ('arm', 'link_1'):
            spec.add_exclude(bodyname1='table', bodyname2=f'{a}__{body}')
    F.finish(spec, tinfo)
    return spec, dict(head=d, p=p, layout=lay, options=o, flex=tinfo)


def compile_scene(p, lay=None, o=T.Options(), robot_xml=None, cache=None):
    flex = isinstance(o, F.FlexOptions)
    spec, info = (build_flex if flex else build)(p, lay, o, robot_xml, cache)
    m = spec.compile()
    info.update(index_flex(m, info) if flex else index(m, p, info['head']))
    return m, info


def _arm_index(m, out):
    act = {m.actuator(i).name: i for i in range(m.nu)}
    for a in ARMS:
        out[f'{a}_act'] = [act[f'{a}__joint{k}'] for k in range(1, 7)]
        out[f'{a}_grip_act'] = act[f'{a}__gripper']
        out[f'{a}_qadr'] = [m.jnt_qposadr[m.joint(f'{a}__joint{k}').id] for k in range(1, 7)]
        out[f'{a}_vadr'] = [m.jnt_dofadr[m.joint(f'{a}__joint{k}').id] for k in range(1, 7)]
        out[f'{a}_finger_qadr'] = [m.jnt_qposadr[m.joint(f'{a}__{f}_finger').id] for f in ('left', 'right')]
        out[f'{a}_grasp'] = m.site(f'{a}__grasp_site').id
        out[f'{a}_tcp'] = m.site(f'{a}__tcp_site').id
        out[f'{a}_pads'] = [m.geom(f'{a}__{f}_pad').id for f in ('left', 'right')]
        out[f'{a}_bodies'] = [i for i in range(m.nbody) if m.body(i).name.startswith(f'{a}__')]
    return out


def index_flex(m, info):
    """Ids of the flex scene: head, strap columns (vertex ids, root to tip), arms."""
    fi = info['flex']
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, fi['strap'])
    cols = m.flex_vertadr[f] + np.arange(2 * fi['nx']).reshape(fi['nx'], 2)
    out = dict(tie_body=m.body('tie').id, tie_qadr=m.jnt_qposadr[m.joint('tie').id], tie_vadr=m.jnt_dofadr[m.joint('tie').id],
               pawl_tip=m.site('pawl_tip').id, slot_exit=m.site('slot_exit').id, slot_entry=m.site('slot_entry').id,
               cols=cols, col_bodies=m.flex_vertbodyid[cols], flex_id=f)
    return _arm_index(m, out)


# ---------------------------------------------------------------- index of the compiled model

def index(m, p, head):
    """Ids used by the expert, the success test and the env."""
    out = {}
    out['tie_body'] = m.body('tie').id
    out['tie_qadr'] = m.jnt_qposadr[m.joint('tie').id]
    out['tie_vadr'] = m.jnt_dofadr[m.joint('tie').id]
    out['pawl_tip'] = m.site('pawl_tip').id
    out['tail_tip'] = m.site('tie_s_tip').id
    out['slot_exit'] = m.site('slot_exit').id
    segs = [i for i in range(m.nbody) if m.body(i).name.startswith('tie_s')]
    out['segments'] = segs
    # tooth locking faces: per toothed segment the geoms are [box, (post, ramp) * slots]; post k exists if k < n
    pitch, lock = p['tooth_pitch'], P.fixed('tooth_lock_face') * p['tooth_pitch']
    faces = []
    for b in segs:
        g0 = m.body_geomadr[b]
        ng = m.body_geomnum[b]
        if ng < 3:
            continue    # taper
        length = 2 * m.geom_size[g0][0]
        n = int(round(length / pitch))
        for k in range(n):
            faces.append((b, k * pitch, p['strap_thickness'] / 2 + p['tooth_height'] / 2))
    out['tooth_body'] = np.array([f[0] for f in faces])
    out['tooth_local'] = np.array([[f[1], 0, f[2]] for f in faces])
    out['tooth_order'] = np.arange(len(faces))   # root -> tail
    _arm_index(m, out)
    out['tie_geoms'] = [i for i in range(m.ngeom) if m.geom_bodyid[i] in segs or m.geom_bodyid[i] in (out['tie_body'], m.body('pawl').id)]
    return out


def tooth_faces_C(m, d, info):
    """Locking-face points (root -> tail order) in the channel frame C."""
    _, o, Rc = tip_in_slot(m, d, info)
    xb = d.xpos[info['tooth_body']]
    Rb = d.xmat[info['tooth_body']].reshape(-1, 3, 3)
    q = xb + np.einsum('nij,nj->ni', Rb, info['tooth_local'])
    return (q - o) @ Rc, o, Rc


def teeth_past(m, d, info):
    """Locking faces past the pawl tip, counted only along a strap that really runs through the slot.

    A face counts when it lies past the pawl tip (x_C > x_pawl + r) and belongs to the contiguous run of faces that
    starts inside the slot window and keeps advancing along x_C toward the tail (a strap lying beside or over the head
    counts 0)."""
    f, o, Rc = tooth_faces_C(m, d, info)
    hd = info['head']
    xp = float((Rc.T @ (d.site_xpos[info['pawl_tip']] - o))[0]) + hd['r']
    inside = (f[:, 0] >= 0) & (f[:, 0] <= hd['depth']) & (np.abs(f[:, 1]) < hd['half_in'] + 3e-4) &              (f[:, 2] > -3e-4) & (f[:, 2] < hd['hc'] + 3e-4)
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return 0
    n, last = 0, -1.0
    for i in range(idx[0], len(f)):
        x = f[i, 0]
        if i > idx[0] and (x < last - 1e-4 or np.hypot(f[i, 1], f[i, 2] - hd['hc'] / 2) > 0.02):
            break
        last = x
        n += int(x > xp)
    return n


def tip_in_slot(m, d, info):
    """Tail tip position in the channel frame C (x_C along the feed, origin at the slot entry floor)."""
    R = d.xmat[info['tie_body']].reshape(3, 3)
    hd = info['head']
    # C in T: origin (cx, 0, cz), x_C = -z_T, y_C = y_T, z_C = +x_T
    cx = -(hd['length'] / 2 - hd['floor'])
    cz = hd['depth'] / 2
    origin = d.xpos[info['tie_body']] + R @ np.array([cx, 0, cz])
    Rc = np.stack([-R[:, 2], R[:, 1], R[:, 0]], axis=1)
    return Rc.T @ (d.site_xpos[info['tail_tip']] - origin), origin, Rc
