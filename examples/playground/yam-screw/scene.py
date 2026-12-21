"""MuJoCo scene of the yam-screw task: bimanual YAM ABC, fixed board with three countersunk M3 holes, three M3x5 screws,
a PH1 bit and the electric screwdriver. Only features that MJWarp 4.1 has: convex meshes, slide/hinge/free joints,
fixed tendons, tendon and weld equalities (eq_active), touch sensors, a general actuator, xfrc_applied.

    m, info = compile_scene(params.nominal(), robot_xml)
"""
import copy
import math
import os
from pathlib import Path

import mujoco
import numpy as np

import board as B
import params as P

NSEG = 16
CAD = Path(__file__).resolve().parent / 'cad' / 'driver'    # visual meshes of the driver and the bit (cad/driver.py)
VISUAL = 'contype="0" conaffinity="0" density="0" group="1"'  # drawn only; the collision parts next to them are group 3
# small parts in the pads: torsional and rolling friction and a stiff impedance, or they creep out of the pinch
PART_FRICTION = os.environ.get('YS_PART_FRICTION', '0.005 0.0005')
PART_CONDIM = os.environ.get('YS_PART_CONDIM', '6')
PART_IMP = os.environ.get('YS_PART_IMP', '0.9995')
ARMS = ('left', 'right')
HOME = np.array([0, 1.047, 1.047, 0, 0, 0])
# the composed bimanual robot (two yam-v1-linear-4310 arms), data store cable-tie-expert-cs-v1/derived/robot (SHA256SUMS)
ROBOT_XML = (Path(os.environ.get('ARS_EXPERIMENT_DATA', 'data'))
             / 'cable-tie-expert-cs-v1/derived/robot/bimanual/yam-abc-bimanual/model.xml')


def _cylinders():
    """The round collision parts: name -> (radius, half length, sides). As meshes (prisms with the vertices on the circle)
    their pairs with boxes and meshes run MJWarp's discrete GJK/EPA, which resolves shallow flat contacts; cylinder geoms
    against boxes, meshes and cylinders do not (gpu.py)."""
    zw = P.BIT_L - 2 * P.BLADE[2]
    z0 = P.SOCKET_D + 0.002
    return dict(shank=(P.SH_R, (P.SCREW_L - P.HEAD_K) / 2, 24), bitshaft=(P.BIT_SHAFT_R, (zw - P.BIT_TAPER_END) / 2, 24),
                knurl=(P.KNURL_R, (P.KNURL_END - z0) / 2, 48), drvbody=(P.DRV_R, (P.DRV_L - P.KNURL_END) / 2, 48),
                sockfloor=(P.NOSE_R, 0.001, 32))


def _cyl(kind):
    """geom type and mesh of one round collision part."""
    return f'type="mesh" mesh="cyl_{kind}"'


def robot_xml_path():
    """The composed yam-abc-bimanual model.xml: YS_ROBOT_XML, else ROBOT_XML (the data store copy the cable tie uses; its
    arms are the in-repo pack content/robots/arms/yam-v1-linear-4310, whose control control.py reads)."""
    x = Path(os.environ.get('YS_ROBOT_XML') or ROBOT_XML)
    if not x.exists():
        raise SystemExit(f'{x}: the composed yam-abc-bimanual model.xml is missing (ARS_EXPERIMENT_DATA or YS_ROBOT_XML)')
    return x.resolve()


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return ' '.join(f'{v:.8f}' for v in q)


def _pts(a):
    return ' '.join(f'{v:.7f}' for p in a for v in p)


def _ring(r, z, n=24, a0=0.0):
    return [(r * math.cos(a0 + 2 * math.pi * j / n), r * math.sin(a0 + 2 * math.pi * j / n), z) for j in range(n)]


def _assets():
    out = [B.assets_xml()]    # printed board and seat (board.py): hole wedges and the key prisms
    out += [f'<mesh name="cyl_{k}" vertex="{_pts(_ring(r, -h, n) + _ring(r, h, n))}"/>' for k, (r, h, n) in _cylinders().items()]
    # screw (frame: origin at the tip, z towards the head): head base under the recess floor + 4 quadrants around the cross
    sh_l, zf = P.SCREW_L - P.HEAD_K, P.SCREW_L - P.RECESS
    out.append(f'<mesh name="hbase" vertex="{_pts(_ring(P.SH_R, sh_l) + _ring(P.SH_R + (zf - sh_l), zf))}"/>')
    for q in range(4):
        v = []
        for z, r in ((zf, P.SH_R + (zf - sh_l)), (P.SCREW_L - P.LAND, P.HEAD_DK / 2), (P.SCREW_L, P.HEAD_DK / 2)):
            a0 = math.asin(P.SLOT_HALF / r)
            v.append((P.SLOT_HALF, P.SLOT_HALF, z))
            v += [(r * math.cos(a0 + (math.pi / 2 - 2 * a0) * j / 5), r * math.sin(a0 + (math.pi / 2 - 2 * a0) * j / 5), z) for j in range(6)]
        c, s = math.cos(q * math.pi / 2), math.sin(q * math.pi / 2)
        out.append(f'<mesh name="hq{q}" vertex="{_pts([(c * x - s * y, s * x + c * y, z) for x, y, z in v])}"/>')
    # bit (frame: origin at the shank end, z towards the tip): chamfered hex shank, taper to the shaft, core cone, wings
    rc = P.BIT_AF / 2 / math.cos(math.pi / 6)
    out.append(f'<mesh name="bithex" vertex="{_pts(_ring(0.7 * rc, 0, 6, math.pi / 6) + _ring(rc, 0.001, 6, math.pi / 6) + _ring(rc, P.BIT_HEX_L, 6, math.pi / 6))}"/>')
    out.append(f'<mesh name="bittaper" vertex="{_pts(_ring(rc, P.BIT_HEX_L, 6, math.pi / 6) + _ring(P.BIT_SHAFT_R, P.BIT_TAPER_END, 12))}"/>')
    b, bl = P.BLADE, []
    for zr, sx, sy in ((0.0, P.BLADE_TIP[0], P.BLADE_TIP[1]), (P.BLADE_TIP[2], b[0], b[1]), (2 * b[2], b[0], b[1])):
        bl += [(u * sx, v * sy, P.BIT_L - zr) for u in (-1, 1) for v in (-1, 1)]
    out.append(f'<mesh name="blade_a" vertex="{_pts(bl)}"/><mesh name="blade_b" vertex="{_pts([(y, x, z) for x, y, z in bl])}"/>')
    out.append(f'<mesh name="bitneck" vertex="{_pts(_ring(P.BIT_SHAFT_R, P.BIT_L - 2 * b[2], 12) + _ring(*P.BIT_CORE, 12))}"/>')
    # driver (frame: origin at the nose tip, z towards the rear): one wall of the hex socket with the nose's stepped
    # outside, one sector of the sleeve front around the nose (flat inside, clear of the turning nose)
    ri, t = P.SOCKET_AF / 2, math.pi / 6
    wall = []
    for z, r in ((0, P.NOSE_R_TIP), (P.NOSE_L, P.NOSE_R), (P.SOCKET_D, P.NOSE_R)):
        wall += [(ri, -ri * math.tan(t), z), (ri, ri * math.tan(t), z)] + [(r * math.cos(t * k / 2), r * math.sin(t * k / 2), z) for k in range(-2, 3)]
    out.append(f'<mesh name="sockwall" vertex="{_pts(wall)}"/>')
    t, front = math.pi / 8, []
    for z in (P.NOSE_L, P.SOCKET_D + 0.002):
        front += [(P.SLEEVE_BORE, -P.SLEEVE_BORE * math.tan(t), z), (P.SLEEVE_BORE, P.SLEEVE_BORE * math.tan(t), z)]
        front += [(P.KNURL_R * math.cos(t * k / 2), P.KNURL_R * math.sin(t * k / 2), z) for k in range(-2, 3)]
    out.append(f'<mesh name="sleevefront" vertex="{_pts(front)}"/>')
    out += [f'<mesh name="{path.stem}" file="{path}"/>' for path in sorted(CAD.glob('*.stl'))]
    return ''.join(out)


def frames(p):
    """The per-scene body frames as the XML writes them: name -> (pos, quat) strings. Free bodies (screws, bit, driver)
    start there; the board and the plugs (thread start angles) are fixed there. model_fields reads the same strings."""
    out = {}
    for j, (x, y, yaw) in enumerate(p.screws):
        # lying on the tray floor: z axis horizontal along the yaw, lifted a little; it settles on the head rim and the tip
        out[f'screw{j}'] = (f'{x} {y} {P.BOARD_H - P.TRAY_D + 0.0022}', _quat(_rz(yaw) @ _ry(math.pi / 2 - 0.26)))
    x, y, yaw = p.bit
    out['bit'] = (f'{x} {y} {P.BOARD_H - P.TRAY_D + 0.0024}', _quat(_rz(yaw) @ _ry(math.pi / 2) @ _rz(p.bit_flat * math.pi / 3)))
    x, y, yaw = p.driver
    # frame: origin at the nose tip, z towards the rear, button on +x. Lying: z horizontal along the yaw, x up (+ roll).
    R = np.column_stack([[0, 0, 1.], [math.sin(yaw), -math.cos(yaw), 0], [math.cos(yaw), math.sin(yaw), 0]]) @ _rz(p.driver_roll)
    out['driver'] = (f'{x} {y} {P.KNURL_R + 0.0005}', _quat(R))
    bx, by = p.board_xy
    out['board'] = (f'{bx} {by} {P.BOARD_H}', _pts([[math.cos(p.board_yaw / 2), 0, 0, math.sin(p.board_yaw / 2)]]))
    for i, ph in enumerate(p.thread_phase):
        out[f'plug{i}'] = (f'0 {(i - 1) * P.CELL} {P.THREAD_Z}', f'{math.cos(ph / 2)} 0 0 {math.sin(ph / 2)}')
    return out


def _frame(p, name):
    pos, quat = frames(p)[name]
    return f'pos="{pos}" quat="{quat}"'


def _screw(p, j):
    sh_l = P.SCREW_L - P.HEAD_K
    g = [f'<geom name="s{j}_shank" class="screw" {_cyl('shank')} pos="0 0 {sh_l / 2}"/>',
         f'<geom name="s{j}_hbase" class="screw" type="mesh" mesh="hbase"/>']
    # the prism does not touch the plug (conaffinity 1); a massless disc at the tip does (plug: contype 2), so the
    # tip on the thread start is the analytic sphere-cylinder pair
    g[0] = g[0].replace('/>', ' conaffinity="1"/>')
    g.append(f'<geom name="s{j}_tip" class="screw" type="cylinder" pos="0 0 {P.TIP_H / 2}" size="{P.SH_R} {P.TIP_H / 2}" '
             f'contype="0" conaffinity="2" density="0" group="3"/>')
    g += [f'<geom name="s{j}_hq{q}" class="screw" type="mesh" mesh="hq{q}"/>' for q in range(4)]
    return (f'<body name="screw{j}" {_frame(p, f"screw{j}")}><freejoint name="screw{j}"/>{"".join(g)}'
            f'<site name="s{j}_tip" pos="0 0 0" size="0.0003"/></body>')


def _bit(p):
    zw = P.BIT_L - 2 * P.BLADE[2]             # the shaft ends where the wings and the core cone start
    return (f'<body name="bit" {_frame(p, "bit")}><freejoint name="bit"/>'
            f'<geom name="bit_hex" class="bit" type="mesh" mesh="bithex" group="3"/>'
            f'<geom name="bit_taper" class="bit" type="mesh" mesh="bittaper" group="3"/>'
            f'<geom name="bit_shaft" class="bit" {_cyl('bitshaft')} pos="0 0 {(P.BIT_TAPER_END + zw) / 2}" group="3"/>'
            f'<geom name="bit_neck" class="bit" type="mesh" mesh="bitneck" group="3"/>'
            f'<geom name="bit_tipa" class="bit" type="mesh" mesh="blade_a" friction="0.2" group="3"/>'
            f'<geom name="bit_tipb" class="bit" type="mesh" mesh="blade_b" friction="0.2" group="3"/>'
            f'<geom name="bit_v" type="mesh" mesh="ph1_bit" {VISUAL} rgba=".62 .63 .65 1"/>'
            f'<site name="bit_end" pos="0 0 0" size="0.0003"/><site name="bit_tip" pos="0 0 {P.BIT_L}" size="0.0003"/></body>')


def _driver(p, sr, imp):
    lim = f'solreflimit="{sr} 1" solimplimit="{imp} {imp} 0.001"'
    k = p.btn_force / (P.BTN_TRAVEL + 0.0002)
    # Collision (group 3): the outside of the real tool. Sleeve: a cylinder behind the socket floor, eight sectors
    # around the nose in front of it (the socket is deeper than the nose is long, and the nose turns). Tube and knob:
    # one cylinder. Pad: the R half is the button (1 mm slide); the L half is drawn only, a fixed box there blocks the
    # finger that presses R (its pad is wider than half the rocker). Nose: six socket walls and the
    # floor, all on the spindle. Drawn (group 1): the meshes of cad/driver.py, massless.
    z0 = P.SOCKET_D + 0.002
    turn = lambda a: f'{math.cos(a / 2)} 0 0 {math.sin(a / 2)}'
    walls = ''.join(f'<geom name="sock{i}" class="drv" type="mesh" mesh="sockwall" quat="{turn(i * math.pi / 3)}" mass="0.0004" group="3"/>' for i in range(6))
    front = ''.join(f'<geom name="drv_front{i}" class="drv" type="mesh" mesh="sleevefront" quat="{turn(i * math.pi / 4)}" group="3"/>' for i in range(8))
    bx, hz = P.DRV_R + P.BTN_PROUD - 0.0011, P.BTN_LEN / 2
    pad = f'size="0.0011 {P.BTN_W / 2} {hz}" group="3" rgba=".05 .05 .05 1"'
    m_wall, m_floor, m_btn = 0.0004, 0.0016, 0.0005
    mass = P.DRV_MASS - 6 * m_wall - m_floor - m_btn      # the tube with everything fixed in it; the whole tool: DRV_MASS at DRV_COM
    com = (P.DRV_MASS * P.DRV_COM - 6 * m_wall * P.SOCKET_D / 2 - m_floor * (P.SOCKET_D + 0.001) - m_btn * (P.PAD_Z - hz)) / mass
    return f'''
  <body name="driver" {_frame(p, "driver")}><freejoint name="driver"/>
   <inertial pos="0 0 {com}" mass="{mass}" diaginertia="{P.DRV_INERTIA[0]} {P.DRV_INERTIA[0]} {P.DRV_INERTIA[1]}"/>
   <geom name="drv_knurl" class="drv" {_cyl('knurl')} pos="0 0 {(z0 + P.KNURL_END) / 2}" group="3"/>
   {front}
   <geom name="drv_body" class="drv" {_cyl('drvbody')} pos="0 0 {(P.KNURL_END + P.DRV_L) / 2}" group="3"/>
   <geom name="drv_v_shell" type="mesh" mesh="drv_shell" {VISUAL} rgba=".33 .33 .34 1"/>
   <geom name="drv_v_sleeve" type="mesh" mesh="drv_sleeve" {VISUAL} rgba=".2 .2 .21 1"/>
   <geom name="drv_v_bezel" type="mesh" mesh="drv_bezel" {VISUAL} rgba=".03 .03 .03 1"/>
   <geom name="drv_v_padl" type="mesh" mesh="drv_pad_l" {VISUAL} rgba=".06 .06 .06 1"/>
   <geom name="drv_v_marks" type="mesh" mesh="drv_marks" {VISUAL} rgba=".75 .75 .75 1"/>
   <geom name="drv_v_cap" type="mesh" mesh="drv_endcap" {VISUAL} rgba=".04 .04 .04 1"/>
   <site name="drv_hold" pos="0 0 0.115" size="0.001"/>
   <body name="button" pos="{bx} 0 {P.BTN_Z}">
    <joint name="btn" type="slide" axis="-1 0 0" range="0 {P.BTN_TRAVEL}" limited="true" stiffness="{k}" springref="-0.0002" damping="0.5" armature="0.02" {lim}/>
    <geom name="btn" class="drv" type="box" pos="0 0 {P.PAD_Z - hz - P.BTN_Z}" {pad} mass="{m_btn}"/>
    <geom name="btn_v_pad" type="mesh" mesh="drv_pad_r" pos="{-bx} 0 {-P.BTN_Z}" {VISUAL} rgba=".06 .06 .06 1"/>
    <geom name="btn_v_mark" type="mesh" mesh="drv_mark_r" pos="{-bx} 0 {-P.BTN_Z}" {VISUAL} rgba=".75 .75 .75 1"/>
   </body>
   <body name="spindle">
    <joint name="spin" type="hinge" axis="0 0 1" armature="{P.SPIN_ARMATURE}" damping="1e-5"/>
    {walls}
    <geom name="sock_floor" class="drv" {_cyl('sockfloor')} pos="0 0 {P.SOCKET_D + 0.001}" mass="{m_floor}" group="3"/>
    <geom name="spin_v_nose" type="mesh" mesh="drv_nose" {VISUAL} rgba=".1 .1 .11 1"/>
    <site name="socket" pos="0 0 {P.SOCKET_D}" size="0.0003"/>
   </body>
  </body>'''


def scene_xml(p, robot_xml):
    sr, imp = 2 * p.dt, 0.998
    stiff = f'solref="{sr} 1" solimp="{imp} {imp} 0.001"'
    plugs, tendons, eqs, sens = [], [], [], []
    for i in range(3):
        plugs.append(f'''
   <body name="plug{i}" {_frame(p, f"plug{i}")}>
    <joint name="th{i}_s" type="slide" axis="0 0 1" armature="0.05"/>
    <joint name="th{i}_phi" type="hinge" axis="0 0 1" frictionloss="{p.thread_torque}" armature="1e-7" solreffriction="{sr} 1" solimpfriction="{imp} {imp} 0.001"/>
    <geom name="plug{i}" type="sphere" pos="0 0 {-P.PLUG_R}" size="{P.PLUG_R}" mass="0.0002" contype="2" conaffinity="0" condim="4" friction="0.05 0.0005" priority="4" {stiff} rgba=".4 .4 .1 1" group="3"/>
    <site name="plug{i}" type="cylinder" pos="0 0 -0.0005" size="0.002 0.001" group="4"/>
   </body>''')
        tendons.append(f'<fixed name="helix{i}"><joint joint="th{i}_s" coef="1"/><joint joint="th{i}_phi" coef="{-P.LEAD}"/></fixed>')
        eqs.append(f'<tendon name="helix{i}" tendon1="helix{i}" {stiff}/>')
        sens.append(f'<touch name="tip{i}" site="plug{i}"/>')
        eqs += [f'<weld name="thread{i}_{j}" body1="plug{i}" body2="screw{j}" relpose="0 0 0 1 0 0 0" active="false" {stiff}/>' for j in range(3)]
    return f'''<mujoco model="yam-screw"><include file="{robot_xml}"/>
 <asset>{_assets()}</asset>
 <default>
  <default class="board"><geom friction="{p.mu_seat}" priority="3" {stiff} rgba=".9 .89 .86 1"/>
   <default class="base"><geom friction="0.5" priority="0" rgba=".5 .52 .55 1"/></default></default>
  <default class="screw"><geom density="7850" friction="{p.mu_part} {PART_FRICTION}" condim="{PART_CONDIM}" priority="2" conaffinity="3" solref="{sr} 1" solimp="{PART_IMP} {PART_IMP} 0.001" rgba=".07 .07 .08 1"/></default>
  <default class="bit"><geom density="7850" friction="{p.mu_part} {PART_FRICTION}" condim="{PART_CONDIM}" priority="2" solref="{sr} 1" solimp="{PART_IMP} {PART_IMP} 0.001" rgba=".5 .5 .52 1"/></default>
  <default class="drv"><geom friction="0.8 0.005 0.0002" condim="6" priority="2" {stiff}/></default>
 </default>
 <worldbody>
  <geom name="table" type="plane" size="1 1 0.1" friction="0.5" rgba=".86 .84 .8 1"/>
  <body name="board" {_frame(p, "board")}>{B.geoms_xml('board', 'base')}
   <body name="seat">{B.geoms_xml('seat', 'board')}{"".join(plugs)}</body></body>
  {"".join(_screw(p, j) for j in range(3))}
  {_bit(p)}
  {_driver(p, sr, imp)}
 </worldbody>
 <contact>{"".join(f'<exclude body1="seat" body2="plug{i}"/>' for i in range(3))}</contact>
 <tendon>{"".join(tendons)}</tendon>
 <equality>{"".join(eqs)}</equality>
 <sensor>{"".join(sens)}</sensor>
 <actuator>
  <general name="motor" joint="spin" biastype="affine" gainprm="{P.MOTOR_GAIN}" biasprm="0 0 {-P.MOTOR_GAIN}" forcerange="{-p.torque} {p.torque}" ctrlrange="-30 30"/>
 </actuator>
</mujoco>'''


def compile_scene(p, robot_xml=None):
    robot_xml = Path(robot_xml or robot_xml_path()).resolve()
    spec = mujoco.MjSpec.from_string(scene_xml(p, robot_xml))
    spec.option.timestep = p.dt
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    for k in list(spec.keys):
        spec.delete(k)
    m = spec.compile()
    return m, index(m, p)


def index(m, p):
    jq = lambda n: int(m.jnt_qposadr[m.joint(n).id])
    jv = lambda n: int(m.jnt_dofadr[m.joint(n).id])
    info = dict(p=p, top=P.BOARD_H)
    for a in ARMS:
        js = [f'{a}__joint{i}' for i in range(1, 7)]
        info[f'{a}_grasp'] = m.site(f'{a}__grasp_site').id
        info[f'{a}_qadr'] = [jq(j) for j in js]
        info[f'{a}_vadr'] = [jv(j) for j in js]
        info[f'{a}_act'] = [m.actuator(j).id for j in js]
        info[f'{a}_grip'] = m.actuator(f'{a}__gripper').id
        info[f'{a}_fq'] = [jq(f'{a}__left_finger'), jq(f'{a}__right_finger')]
        info[f'{a}_pads'] = [m.geom(f'{a}__left_pad').id, m.geom(f'{a}__right_pad').id]
    info['screw_body'] = [m.body(f'screw{j}').id for j in range(3)]
    info['screw_q'] = [jq(f'screw{j}') for j in range(3)]
    info['screw_v'] = [jv(f'screw{j}') for j in range(3)]
    info['plug_body'] = [m.body(f'plug{i}').id for i in range(3)]
    info['th_s'] = [(jq(f'th{i}_s'), jv(f'th{i}_s')) for i in range(3)]
    info['th_phi'] = [(jq(f'th{i}_phi'), jv(f'th{i}_phi')) for i in range(3)]
    info['weld'] = [[m.eq(f'thread{i}_{j}').id for j in range(3)] for i in range(3)]
    info['touch'] = [int(m.sensor_adr[m.sensor(f'tip{i}').id]) for i in range(3)]
    info['board'], info['seat'] = m.body('board').id, m.body('seat').id
    info['bit'], info['bit_q'], info['bit_v'] = m.body('bit').id, jq('bit'), jv('bit')
    info['bit_end'], info['bit_tip'] = m.site('bit_end').id, m.site('bit_tip').id
    info['driver'], info['driver_q'], info['driver_v'] = m.body('driver').id, jq('driver'), jv('driver')
    info['spindle'], info['socket'] = m.body('spindle').id, m.site('socket').id
    info['spin'] = (jq('spin'), jv('spin'))
    info['btn'] = jq('btn')
    info['motor'] = m.actuator('motor').id
    info['drv_hold'] = m.site('drv_hold').id
    robot = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(('left__', 'right__'))]
    info['robot_geoms'] = set(robot)
    for a in ARMS:
        info[f'{a}_geoms'] = [g for g in robot if m.body(int(m.geom_bodyid[g])).name.startswith(a + '__') and (m.geom_contype[g] or m.geom_conaffinity[g])]
    objb = set(info['screw_body']) | {info['bit'], info['driver'], info['spindle'], m.body('button').id, info['board'], info['seat']} | set(info['plug_body'])
    info['object_geoms'] = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in objb}
    # geoms and dofs whose values come from Params (model_fields)
    info['part_geoms'] = [m.geom(f's{j}_{n}').id for j in range(3) for n in ('shank', 'hbase', 'tip', 'hq0', 'hq1', 'hq2', 'hq3')]
    info['part_geoms'] += [m.geom(f'bit_{n}').id for n in ('hex', 'taper', 'shaft', 'neck')]
    info['seat_geoms'] = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == info['seat']]
    return info


FIELDS = ('body_pos', 'body_quat', 'qpos0', 'qpos_spring', 'geom_friction', 'dof_frictionloss', 'actuator_forcerange', 'jnt_stiffness')


def model_fields(m, info, p):
    """Every model value that differs between scenes of the same structure: {field: (rows, values)} for the fields in
    FIELDS. A model compiled from p equals the model compiled from any other Params with these rows set (scene_test.py);
    gpu.Sim sets them per world. m is any model of the scene (it supplies the values that do not depend on p)."""
    if p.dt != m.opt.timestep:
        raise ValueError('scenes of one model share the time step')
    vec = lambda s: np.array(s.split(), float)
    unit = lambda q: q / np.linalg.norm(q)
    fr = frames(p)
    bodies = [m.body(n).id for n in fr]
    pos, quat = np.array([vec(fr[n][0]) for n in fr]), np.array([unit(vec(fr[n][1])) for n in fr])
    free = ['bit', 'driver'] + [f'screw{j}' for j in range(3)]
    q0 = np.concatenate([np.arange(a, a + 7) for a in (int(m.jnt_qposadr[m.joint(n).id]) for n in free)])
    q0v = np.concatenate([np.r_[vec(fr[n][0]), unit(vec(fr[n][1]))] for n in free])
    g = np.r_[info['part_geoms'], info['seat_geoms']]
    fric = m.geom_friction[g].copy()
    fric[:, 0] = [p.mu_part] * len(info['part_geoms']) + [p.mu_seat] * len(info['seat_geoms'])
    phi = np.array([int(m.jnt_dofadr[m.joint(f'th{i}_phi').id]) for i in range(3)])
    btn = m.joint('btn').id
    return dict(body_pos=(np.array(bodies), pos), body_quat=(np.array(bodies), quat), qpos0=(q0, q0v), qpos_spring=(q0, q0v), geom_friction=(g, fric),
                dof_frictionloss=(phi, np.full(3, p.thread_torque)),
                actuator_forcerange=(np.array([info['motor']]), np.array([[-p.torque, p.torque]])),
                jnt_stiffness=(np.array([btn]), np.array([p.btn_force / (P.BTN_TRAVEL + 0.0002)])))


def for_scene(m, info, p):
    """A copy of the CPU model m with the scene p (model_fields) and its index; no compile."""
    m2 = copy.copy(m)
    for f, (rows, vals) in model_fields(m, info, p).items():
        getattr(m2, f)[rows] = vals
    return m2, dict(info, p=p)


def reset(m, d, info):
    """Home pose, grippers open, spindle at its start angle."""
    mujoco.mj_resetData(m, d)
    for a in ARMS:
        d.qpos[info[f'{a}_qadr']] = HOME
        d.qpos[info[f'{a}_fq']] = 0.03
        d.ctrl[info[f'{a}_act']] = HOME
        d.ctrl[info[f'{a}_grip']] = 0.03
    d.qpos[info['spin'][0]] = info['p'].spindle0
    mujoco.mj_forward(m, d)
