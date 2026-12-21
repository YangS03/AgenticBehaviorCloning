"""RETF mailer box (FEFCO 0427 style) as rigid panels on hinge creases, its folding arms and their schedule.

`python mailer.py` writes rig/model.xml; run.py imports this file for the dimensions and the arm schedule.

Panel frame: x along the crease, y into the panel, z = inner normal (the side the panel folds toward). A crease is a
hinge on the line where the two panels' inner faces meet, so a fold puts the board thickness on the outside.

Arms: one world-mounted paddle per crease, turning about that crease's axis as it lies when the fold is made (earlier
folds at 90 deg). A paddle touches only the panel it folds (contact bits), so the arms need no path planning around
the rest of the box; each waits at a park angle out of its panel's way, swings round the panel's outer side to just
behind it, folds it past 90 deg and then holds it at 90 deg until every fold is done (HOLDERS and FINGERS below are the
extra hands). Then all arms let go together and park. The bottom panel is fixed to the table (a hand holding it).
Nothing pins or welds the closed box: the tuck stays inside the front wall by contact and friction only.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Board: single-wall B-flute, grade B370 of Garbowski et al. 2022 (Sensors 22:4800): 2.83 mm, 393 g/m^2.
T = .0028
DENSITY = .393 / T                    # kg/m^3 of the board taken as a solid slab
FRICTION = .38                        # board on board, static (Kim et al. 2019, mean over corrugated board pairs)
YIELD_DEG = 8.                        # crease yield angle = elastic range = springback after unloading
STIFFNESS_PER_M = 10.7                # crease stiffness per metre of crease [N m/rad/m] -> yield moment 1.5 N m/m
DAMPING_PER_M = .02                   # [N m s/rad/m]
ARMATURE = 2e-5                       # [kg m^2] per crease, keeps the 6.6 mm roll strip's fast mode stable at 1 ms
# Box: inner 300 x 200 x 80 mm (length x depth x height).
L, D, H = .300, .200, .080
C = .0005                             # assembly clearance
S = 2 * T + 2 * C                     # roll-end top strip (between the double crease) width
XB = L / 2 + S + T                    # half length of the bottom panel
WF = 2 * (XB - T - C)                 # front / back wall width: the ears sit between wall end and outer side wall
HO = H - T                            # outer side wall height (the roll top carries the lid at H)
HI = HO - .001                        # inner side wall height (its lower edge clears the bottom by 1 mm)
UF = L / 2 - T - C                    # lid side-flap crease offset (the flaps hang inside the inner side walls)
LLID = D - T - C                      # lid depth: the front tuck drops just inside the front wall
A_MARGIN = .03                        # full-width lid margins at its back and front, resting on the roll tops
E_LEN, V0 = .07, 2 * T                # ear (dust flap) length; ear offset from the wall's bottom crease
E_H = H - 2 * T - .005
HT, HLF = .05, H - .02                # tuck depth, lid side-flap depth
# Tuck lock: a lock ear at each end of the tuck reaches sideways through a slot at the front end of the roll-end (roll
# strip, inner side wall, and the front wall's dust ear behind it). The ear (LOCK_D0..LOCK_D1 below the lid's inner
# face) goes down the slot's channel while the tuck finger bends the tuck in; then the tuck springs back toward the
# front wall and the ear moves under a ledge LOCK_LEDGE deep, so lifting the lid hooks the ear under the ledges (lifting
# swings the ear further forward, under more of the ledge). The rigid stand-in for the tuck lock ears of real mailers,
# where the board's own give lets the ear snap past the slot edge; contact only, no weld.
LOCK_D0, LOCK_D1, LOCK_LEDGE, LOCK_CLEAR = .012, .020, .0008, .0025
LOCK_X = XB - .0005                   # outer end of a lock ear (|x|): through the dust ear, short of the outer side wall
SPACING = .8                          # plastic box at x = -SPACING/2, elastic box at +SPACING/2
TABLE_TOP = .02
TIMESTEP = .001

# name: parent, (u, v) on the parent, yaw [deg], width, length, stage, paddle (r0, r1), park angle before/after [deg]
PANELS = {
    'tuck': ('lid', (0, LLID), 0, 2 * UF - 2 * C, HT, 6, (.01, HT - .01), (180, 180)),
    'flap_r': ('lid', (UF, LLID / 2), -90, LLID - 2 * A_MARGIN, HLF, 6, (.01, HLF - .005), (180, 180)),
    'flap_l': ('lid', (-UF, LLID / 2), 90, LLID - 2 * A_MARGIN, HLF, 6, (.01, HLF - .005), (180, 180)),
    'front': ('bottom', (0, -D / 2), 180, WF, H, 1, (.02, .07), (-6, -6)),
    'back': ('bottom', (0, D / 2), 0, WF, H, 1, (.02, .07), (-6, -6)),
    'ear_fl': ('front', (WF / 2, V0 + E_H / 2), -90, E_H, E_LEN, 2, (.01, .06), (180, 180)),
    'ear_fr': ('front', (-WF / 2, V0 + E_H / 2), 90, E_H, E_LEN, 2, (.01, .06), (180, 180)),
    'ear_bl': ('back', (-WF / 2, V0 + E_H / 2), 90, E_H, E_LEN, 2, (.01, .06), (180, 180)),
    'ear_br': ('back', (WF / 2, V0 + E_H / 2), -90, E_H, E_LEN, 2, (.01, .06), (180, 180)),
    'side_l': ('bottom', (-XB, 0), 90, D + 2 * T, HO, 3, (.02, .07), (-6, -6)),
    'side_r': ('bottom', (XB, 0), -90, D + 2 * T, HO, 3, (.02, .07), (-6, -6)),
    'roll_l': ('side_l', (0, HO), 0, D - 2 * C, S, 4, (.0008, S + .05), (180, -45)),
    'roll_r': ('side_r', (0, HO), 0, D - 2 * C, S, 4, (.0008, S + .05), (180, -45)),
    'inner_l': ('roll_l', (0, S), 0, D - 2 * C, HI, 5, (.01, .07), (90, 180)),
    'inner_r': ('roll_r', (0, S), 0, D - 2 * C, HI, 5, (.01, .07), (90, 180)),
    'lid': ('back', (0, H), 0, 2 * UF, LLID, 7, (.08, LLID - .005), (135, -6)),
}
PUSHES = {'roll_l': ('roll_l', 'inner_l'), 'roll_r': ('roll_r', 'inner_r')}   # paddles that fold two panels at once
# Holders: paddles on a panel's inner side that keep it from folding further while a later fold pushes on it (the
# second hand). name: panel, stage, paddle (r0, r1), (park before, hold, park after) [deg]. The lid holder keeps the
# upright lid from tipping forward while the tuck and lid flaps fold; the roll holders keep the 6.6 mm roll strip
# at 90 deg while the inner side walls fold down over the ears.
# Fingers: paddles carried by another arm, turning about a crease of the panel that arm pushes. name: parent arm, panel,
# paddle (r0, r1), (park, hold, park) [deg]. The tuck finger rides on the lid arm and keeps the tuck bent in to 97 deg
# (inside its elastic range) while the lid swings down, so the tuck clears the front wall's top edge; it lets go once the
# lid is down and the tuck springs back against the inside of the front wall.
FINGERS = {
    'tuck_finger': ('lid', 'tuck', (.005, HT - .005), (-60, 97, -60)),
}
HOLDERS = {
    'lid_hold': ('lid', 6, (.08, LLID - .005), (45, 0, 110)),
    'roll_hold_l': ('roll_l', 5, (.0008, S - .0005), (150, 96, 150)),
    'roll_hold_r': ('roll_r', 5, (.0008, S - .0005), (150, 96, 150)),
}
# Fold targets [deg]: past 90 by the springback so a plastic crease rests near 90. A side wall stops on the ears near
# 90, so its arm only goes to 92; an inner side wall stops on the ears too. The tuck arm goes to 100 (the tuck reaches
# 98 against the lid holder's give and rests near 90); the tuck finger bends it in further while the lid swings down.
PEAK = {name: 90 + YIELD_DEG for name in PANELS} | {'side_l': 92, 'side_r': 92, 'inner_l': 94, 'inner_r': 94,
                                                     'tuck': 100}
# After its fold every arm keeps holding its panel at 90 deg (the ears at 92.5, so that an elastic ear pressed back by its
# crease cannot lean into the path of the side wall), like a second hand, until all folds are done; then all arms
# let go together (RELEASE_S). Only arms whose panel rides on a later fold (the tuck and lid flaps on the lid) let go at
# the end of their own stage. Holding everything makes the plastic and the elastic box go through the same assembly; what
# differs is what each does once released.
# Stage timing [s]: settle, then per stage: swing to behind the panel, fold, hold, back off, park.
T0, PRE, FOLD, HOLD, BACK, POST = .3, .3, .6, .2, .4, .3
STAGE = PRE + FOLD + HOLD + BACK + POST
STAGES = max(spec[5] for spec in PANELS.values())
HOLD_DEG = {name: 92.5 if name.startswith('ear_') else 90. for name in PANELS}
HOLD_END = T0 + STAGES * STAGE        # all folds done: the arms start letting go
RELEASE_S = HOLD_END + BACK + POST    # every arm is parked from here on
PADDLE_GAP, PADDLE_HALF = .001, .002
ARM_KP, ARM_INERTIA = 300., .02   # servo 122 rad/s: smooths the 100 Hz control steps
ARM_KV = 2 * (ARM_KP * ARM_INERTIA) ** .5


def rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def quat(R):
    """wxyz quaternion of a rotation matrix."""
    w = np.sqrt(max(0., 1 + np.trace(R))) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    q = np.zeros(4)
    q[i + 1] = np.sqrt(max(0., 1 + R[i, i] - R[j, j] - R[k, k])) / 2
    q[0] = (R[k, j] - R[j, k]) / (4 * q[i + 1])
    q[j + 1] = (R[j, i] + R[i, j]) / (4 * q[i + 1])
    q[k + 1] = (R[k, i] + R[i, k]) / (4 * q[i + 1])
    return q


def frame(name, folded, origin):
    """World (R, p) of a panel's crease frame (before its own fold) with the panels in `folded` at 90 deg."""
    if name == 'bottom':
        return np.eye(3), np.array(origin, dtype=float)
    parent, (u, v), yaw = PANELS[name][:3]
    R, p = frame(parent, folded, origin)
    if parent != 'bottom':
        R = R @ rot_x(90. if parent in folded else 0.)
    return R @ rot_z(yaw), p + R @ np.array([u, v, 0.])


def stiffness(name):
    """Crease rotational stiffness [N m/rad]: per-metre value times crease length."""
    return STIFFNESS_PER_M * PANELS[name][3]


def _smooth(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3 - 2 * x)


def arm_keys(name):
    """(time [s], arm angle [deg]) keyframes of an arm; angles measured like its crease (0 = flat)."""
    if name in FINGERS:   # angle relative to the parent arm, which stands in for the panel it pushes
        parent, _, _, (before, hold, after) = FINGERS[name]
        start = T0 + (PANELS[parent][5] - 1) * STAGE
        # lets go only once the lid is down and held flat, so the tuck lock ears are already in their slots
        return [(0., before), (start + PRE, before), (start + PRE + .3 * FOLD, hold), (start + PRE + FOLD + HOLD, hold),
                (start + PRE + FOLD + HOLD + BACK, after)]
    if name in HOLDERS:
        _, stage, _, (before, hold, after) = HOLDERS[name]
        start = T0 + (stage - 1) * STAGE
        return [(0., before), (start, before), (start + PRE, hold), (start + PRE + FOLD + HOLD, hold),
                (start + STAGE, after)]
    stage, _, parks = PANELS[name][5:]
    # a park angle p > 0 is reached as p - 360: the way round through the panel's outer side, never across the panel
    before, after = (p - 360. if p > 0 else float(p) for p in parks)
    start = T0 + (stage - 1) * STAGE
    behind = -6.
    hold_end = start + PRE + FOLD + HOLD
    keys = [(0., before), (start, before), (start + PRE, behind), (start + PRE + FOLD, PEAK[name]),
            (hold_end, HOLD_DEG[name])]
    if not rides_later_fold(name):
        keys.append((HOLD_END, HOLD_DEG[name]))
        hold_end = HOLD_END
    return keys + [(hold_end + BACK, behind), (hold_end + BACK + POST, after)]


def rides_later_fold(name):
    """Whether a panel moves with a fold made after its own (an ancestor folds in a later stage)."""
    parent = PANELS[name][0]
    while parent != 'bottom':
        if PANELS[parent][5] > PANELS[name][5]:
            return True
        parent = PANELS[parent][0]
    return False


def arm_angle(name, t):
    """Arm angle [deg] at time t: smoothstep between keyframes."""
    keys = arm_keys(name)
    for (t0, a0), (t1, a1) in zip(keys, keys[1:]):
        if t < t1:
            return a0 + (a1 - a0) * _smooth((t - t0) / (t1 - t0)) if t >= t0 else a0
    return keys[-1][1]


def park(name):
    """The angle an arm's joint measures from (its first keyframe): joint q = arm angle - park."""
    return arm_keys(name)[0][1]


def fmt(values):
    return ' '.join(f'{x:.6g}' if abs(x) > 1e-12 else '0' for x in values)


def arms():
    """Every arm: name -> (panel whose crease it turns about, stage, side (-1: outer face, pushes; +1: inner face,
    holds), paddle (r0, r1), panels it touches)."""
    result = {name: (name, spec[5], -1, spec[6], PUSHES.get(name, (name,))) for name, spec in PANELS.items()}
    result.update({name: (panel, stage, 1, radial, (panel,)) for name, (panel, stage, radial, _) in HOLDERS.items()})
    result.update({name: (panel, PANELS[parent][5], -1, radial, (panel,))
                   for name, (parent, panel, radial, _) in FINGERS.items()})
    return result


def contact_bits(box_bit, name):
    """(contype, conaffinity) of a panel: the box's own bit plus the bits of the paddles that touch it (an arm's
    contype is its own bit, 0-20; boxes use bits 21, 22)."""
    affinity = box_bit
    for index, (arm, spec) in enumerate(arms().items()):
        if name in spec[4]:
            affinity |= 1 << index
    return box_bit, affinity


LOCKED = {'inner_l', 'inner_r', 'roll_l', 'roll_r', 'ear_fl', 'ear_fr'}   # panels the lock slots are cut through


def lock_slots():
    """The lock slots as box-frame boxes (lo, hi) in the closed pose (bottom's top face centre = origin): per side a
    channel down from above (behind the ledge) and the pocket under the ledge."""
    ya, back = -D / 2 + C, -D / 2 + C + T + LOCK_CLEAR
    z0, z1 = H - LOCK_D1 - .001, H - LOCK_D0 + .0003
    slots = []
    for s in (-1, 1):
        x = sorted((s * (L / 2 - .002), s * (XB + .001)))
        slots += [((x[0], ya + LOCK_LEDGE, z0), (x[1], back, H + .001)), ((x[0], -D / 2 - T, z0), (x[1], back, z1))]
    return slots


def closed_rect(name, lo, hi):
    """A box-frame box (closed pose) as a rectangle (x0, x1, v0, v1) in the panel's own frame, or None if it misses
    the panel's slab or the panel is not one the lock slots cut."""
    if name not in LOCKED:
        return None
    R, p = frame(name, set(PANELS), (0., 0., 0.))
    R = R @ rot_x(90.)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    local = (corners - p) @ R          # rows: R^T (corner - p)
    (x0, v0, z0), (x1, v1, z1) = local.min(0), local.max(0)
    width, length = PANELS[name][3:5]
    if z1 <= -T or z0 >= 0 or x1 <= -width / 2 or x0 >= width / 2 or v1 <= 0 or v0 >= length:
        return None
    return x0, x1, v0, v1


def panel_geoms(box, name, material, bits):
    width, length = PANELS[name][3:5]
    attrs = f'class="board" material="{material}" contype="{bits[0]}" conaffinity="{bits[1]}"'
    def slab(tag, x0, x1, v0, v1):   # a box of the panel slab over x0..x1 along the crease, v0..v1 into the panel
        return (f'<geom name="{box}_{name}{tag}" size="{fmt([(x1 - x0) / 2, (v1 - v0) / 2, T / 2])}" '
                f'pos="{fmt([(x0 + x1) / 2, (v0 + v1) / 2, -T / 2])}" {attrs}/>')

    cuts = [rect for slot in lock_slots() if (rect := closed_rect(name, *slot)) is not None]
    if cuts:   # the slab minus the lock slots, as a grid of boxes merged along the crease
        xs = sorted({-width / 2, width / 2} | {min(max(x, -width / 2), width / 2) for r in cuts for x in r[:2]})
        vs = sorted({0., length} | {min(max(v, 0.), length) for r in cuts for v in r[2:]})
        geoms = []
        for v0, v1 in zip(vs, vs[1:]):
            run = None
            for x0, x1 in zip(xs, xs[1:]):
                inside = any(r[0] <= (x0 + x1) / 2 <= r[1] and r[2] <= (v0 + v1) / 2 <= r[3] for r in cuts)
                if not inside and x1 - x0 > 1e-5 and v1 - v0 > 1e-5:
                    run = (run[0], x1) if run else (x0, x1)
                elif run:
                    geoms.append(run + (v0, v1)); run = None
            if run:
                geoms.append(run + (v0, v1))
        main = max(geoms, key=lambda g: (g[1] - g[0]) * (g[3] - g[2]))
        geoms = [slab('' if g is main else f'_{k}', *g) for k, g in enumerate(geoms)]
    else:
        geoms = [slab('', -width / 2, width / 2, 0, length)]
    if name == 'tuck':   # lock ears beyond both ends
        for side, tag in ((-1, 'l'), (1, 'r')):
            geoms.append(slab(f'_lock{tag}', *sorted((side * width / 2, side * LOCK_X)), LOCK_D0, LOCK_D1))
    if name == 'lid':   # full-width margins at the back and front of the lid: they rest on the roll tops when closed
        half = (XB + T - UF) / 2
        for side, tag in ((-1, 'l'), (1, 'r')):
            for k, v in enumerate((A_MARGIN / 2, LLID - A_MARGIN / 2)):
                geoms.append(f'<geom name="{box}_lid_margin{k}{tag}" size="{fmt([half, A_MARGIN / 2, T / 2])}" '
                             f'pos="{fmt([side * (UF + half), v, -T / 2])}" {attrs}/>')
    return geoms


def box_xml(box, origin, plastic, box_bit):
    material = 'kraft' if plastic else 'kraft_elastic'
    yield_attr = f' springyield="{YIELD_DEG:g}"' if plastic else ''
    children = {}
    for name, spec in PANELS.items():
        children.setdefault(spec[0], []).append(name)

    def body(name, depth):
        pad = '  ' * depth
        _, (u, v), yaw, width, length = PANELS[name][:5]
        lines = [f'{pad}<body name="{box}_{name}" pos="{fmt([u, v, 0])}" euler="0 0 {yaw:g}">',
                 f'{pad}  <joint name="{box}_{name}" type="hinge" axis="1 0 0" stiffness="{stiffness(name):.4g}" '
                 f'damping="{DAMPING_PER_M * width:.4g}" armature="{ARMATURE:g}"{yield_attr}/>']
        lines += [f'{pad}  {g}' for g in panel_geoms(box, name, material, contact_bits(box_bit, name))]
        lines.append(f'{pad}  <site name="{box}_{name}_edge" pos="{fmt([0, length, 0])}"/>')
        for child in children.get(name, []):
            lines += body(child, depth + 1)
        lines.append(f'{pad}</body>')
        return lines

    lines = [f'      <body name="{box}_bottom" pos="{fmt(origin)}">',
             f'        <geom name="{box}_bottom" class="board" size="{fmt([XB, D / 2, T / 2])}" pos="0 0 {-T / 2:.6g}" '
             f'material="{material}" contype="{box_bit}" conaffinity="{box_bit}"/>']
    for child in children['bottom']:
        lines += body(child, 4)
    return lines + ['      </body>']


# Holders press on narrow strips close to the crease (the roll strip is 6.6 mm wide), where the default soft contact
# would let the strip turn several degrees into the paddle: their contacts use the stiffest stable time constant.
STIFF_CONTACT = f' priority="1" solref="{2 * TIMESTEP:g} 1" solimp=".95 .99 .001"'


def arms_xml(box, origin):
    index = {name: i for i, name in enumerate(arms())}

    def arm_body(arm_name, pos, quat_or_euler, pad):
        panel, _, side, (r0, r1), _ = arms()[arm_name]
        width = PANELS[panel][3]
        arm = f'{box}_arm_{arm_name}'
        if side > 0 or arm_name in FINGERS:   # holders and fingers touch their panel at the hold angle
            z, contact = (PADDLE_HALF if side > 0 else -(T + PADDLE_HALF)), STIFF_CONTACT
        else:
            z, contact = -(T + PADDLE_GAP + PADDLE_HALF), STIFF_CONTACT
        lines = [f'{pad}<body name="{arm}" pos="{fmt(pos)}" {quat_or_euler}>',
                 f'{pad}  <inertial pos="0 0 0" mass="{.01 if arm_name in FINGERS else .5:g}" '
                 f'diaginertia="{ARM_INERTIA:g} {ARM_INERTIA:g} {ARM_INERTIA:g}"/>',
                 f'{pad}  <joint name="{arm}" type="hinge" axis="1 0 0" damping=".05"/>',
                 f'{pad}  <geom name="{arm}" type="box" size="{fmt([.4 * width, (r1 - r0) / 2, PADDLE_HALF])}" '
                 f'pos="{fmt([0, (r0 + r1) / 2, z])}" material="arm" contype="{1 << index[arm_name]}" '
                 f'conaffinity="0"{contact}/>']
        for finger, (parent, finger_panel, _, _) in FINGERS.items():
            if parent == arm_name:   # the finger's crease as it lies on the panel this arm pushes, then its park angle
                _, (u, v), yaw = PANELS[finger_panel][:3]
                R = rot_z(yaw) @ rot_x(park(finger))
                lines += arm_body(finger, [u, v, 0], f'quat="{fmt(quat(R))}"', pad + '  ')
        return lines + [f'{pad}</body>']

    lines = []
    for arm_name, (panel, stage, _, _, _) in arms().items():
        if arm_name in FINGERS:
            continue
        R, p = frame(panel, {n for n, s in PANELS.items() if s[5] < stage}, origin)
        R = R @ rot_x(park(arm_name))   # joint zero = parked
        lines += arm_body(arm_name, p, f'quat="{fmt(quat(R))}"', '      ')
    return lines


def descendants(name):
    return [n for n, spec in PANELS.items() if spec[0] == name for n in [n] + descendants(n)]


def arm_force_limit(name):
    """Arm torque limit [N m]: about twice what holding the panel(s) it touches at 90 deg against elastic creases needs,
    their own creases and the creases folded on top of them (an elastic box's later folds push back on earlier panels),
    plus the arm's own acceleration (smoothstep peak 30 rad/s^2 x inertia)."""
    panels = {m for n in arms()[name][4] for m in [n] + descendants(n)}
    return 2 * sum(stiffness(n) for n in panels) + 30 * ARM_INERTIA * 2


def build():
    boxes = (('plastic', True, 1 << 21), ('elastic', False, 1 << 22))
    out = ['<mujoco model="mailer-box">',
           '  <!-- Generated by mailer.py; edit that file, not this one. Two RETF mailer-box blanks of B-flute board:',
           '       rigid panels on hinge creases. Left (plastic): MuJoCo 4 springyield on every crease. Right (elastic):',
           '       the same creases without yield. World-mounted paddles fold both the same way. -->',
           '  <compiler angle="degree"/>',
           f'  <option timestep="{TIMESTEP:g}" integrator="implicitfast"/>',
           '  <default>',
           '    <geom contype="0" conaffinity="0" condim="3"/>',
           f'    <default class="board"><geom type="box" density="{DENSITY:.4g}" friction="{FRICTION:g}" solref=".004 1"/></default>',
           '  </default>',
           '  <asset>',
           '    <material name="kraft" rgba=".72 .52 .32 1"/>',
           '    <material name="kraft_elastic" rgba=".55 .62 .70 1"/>',
           '    <material name="arm" rgba=".25 .25 .28 1"/>',
           '    <material name="table" rgba=".85 .85 .82 1"/>',
           '  </asset>',
           '  <worldbody>',
           '    <body name="rig">',
           f'      <geom name="table" type="box" size="{fmt([SPACING / 2 + .45, .45, TABLE_TOP / 2])}" '
           f'pos="{fmt([0, .12, TABLE_TOP / 2])}" material="table"/>']
    for k, (box, plastic, bit) in enumerate(boxes):
        origin = [(k - .5) * SPACING, 0., TABLE_TOP + T]
        out += box_xml(box, origin, plastic, bit)
        out += arms_xml(box, origin)
    out += ['    </body>', '  </worldbody>', '  <contact>']
    # the bottom is fixed (welded to the world), so MuJoCo's parent-child filter does not cover its creases
    out += [f'    <exclude body1="{box}_bottom" body2="{box}_{name}"/>' for box, *_ in boxes
            for name, spec in PANELS.items() if spec[0] == 'bottom']
    out += ['  </contact>', '  <actuator>']
    for box, *_ in boxes:
        for name in arms():
            limit = arm_force_limit(name)
            out.append(f'    <position name="{box}_arm_{name}" joint="{box}_arm_{name}" kp="{ARM_KP:g}" kv="{ARM_KV:g}" '
                       f'forcelimited="true" forcerange="{-limit:.3g} {limit:.3g}"/>')
    out += ['  </actuator>', '  <keyframe><key name="home"/></keyframe>', '</mujoco>', '']
    return '\n'.join(out)


if __name__ == '__main__':
    (HERE / 'rig').mkdir(exist_ok=True)
    (HERE / 'rig' / 'model.xml').write_bytes(build().encode())
