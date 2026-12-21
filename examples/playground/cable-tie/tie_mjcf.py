"""MJCF generator for a 2.5 mm class cable tie.

The strap is a hinge chain of box segments (out-of-plane hinge with springyield plasticity, in-plane and twist hinges,
elastic) carrying sawtooth teeth on its toothed face. The head is a rigid slot with a hinged, spring-loaded pawl. The
ratchet works by contact alone: no weld, no equality, no pin, no gripper attachment.

Frames
- Segment: the chain grows along +x toward the tail; +z is the toothed-face normal (+n); y spans the strap width.
- Slot ("channel") frame C: feed direction +x_C (tail enters at x_C = 0), slot floor top at z_C = 0, pawl in the
  roof (+z_C). An inserted strap has its teeth facing +z_C.
- Tie frame T (full tie): origin at the head centre, +x_T along the strap toward the tail, +z_T = +n. The slot axis is
  -z_T, so the tail enters correctly only after the loop is bent toward +n.

Topology is fixed for a given Options (segment counts and tooth slots do not depend on the sampled parameters), so
randomised ties can be batched into one MuJoCo-Warp model with per-world fields (warp_batch.py).
"""
import math
from dataclasses import dataclass

import params as P

MAX_FINE_TEETH = 5        # round(4 mm / 0.8 mm)
MAX_COARSE_TEETH = 10
# Locking-face insert (S3): a stiff box inside each post, flush with the post's locking face, over the post's length,
# touching only the pawl (layer 4). MuJoCo contacts are mass-scaled (negative "absolute" solref is mass-scaled too,
# README S3), and in the task the pawl sits on a 0.03 g free head, so the plain post contact is ~10 N/mm: under a ~5 N
# pull the pawl tip sinks ~0.15 mm into the post, the box-capsule contact normal flips to the post's top face and the
# tip rides over (README S3). The insert is stiff (impedance near 1) so the tip stays on the face. Its top sits
# LOCK_ABOVE_TIP * tooth height above the pawl tip centre (pawl_engagement * h below the tooth top), so every sampled
# engagement gets the same margin; for the nominal tie (engagement 0.55) that is 0.1 h below the tooth top. With the old
# 0.1 margin the tip rode over the insert at 10 N on 24 % (20/84) of the inserted random ties (README, locking at 10 N). A high
# insert alone catches the pawl on insertion: the tip sinks ~0.13 mm into the soft ramp and hits the insert's back face.
# So each slot also carries a stiff copy of the ramp (lock class), lowered until its upper end meets the insert top: the
# pawl slides up the stiff chamfer onto the insert instead of into its back.
LOCK_SOLIMP = '0.999 0.9999 0.0001'
# Lead-in: the LEAD_IN_TEETH tail-most teeth keep the low insert (LEAD_ABOVE_TIP) and no chamfer. On the stiff teeth the
# expert's first strokes jam for steep or stiff pawls (nominal seed 8; 35/96 random ties, mostly at the first tooth);
# with the 4-tooth lead-in the nominal tie passes 36/36 again. Success needs >= 5 teeth, so the tooth that holds at
# success is always a stiff one.
LEAD_IN_TEETH = 4
LEAD_ABOVE_TIP = 0.1
LOCK_ABOVE_TIP = 0.45


@dataclass(frozen=True)
class Options:
    """Model variants. The defaults are the S1 choice; the others reproduce the escape-rate attempts."""
    teeth: str = 'saw'            # 'saw': vertical locking post + ramp; 'rect': probe teeth (0.6 pitch boxes)
    pawl: str = 'blade'           # 'blade': plate + tip capsule across the width; 'rod': probe capsule on the centre line
    pawl_stop: bool = True        # limit pawl lift to just clear one tooth
    roof_scale: float = 1.0       # multiplies slot_roof_clearance (attempt 3 lowers the roof)
    contact: str = 'default'      # 'default' or 'stiff' (stiffer solref/solimp on pawl and teeth)
    noslip: int = 0
    twist: bool = True            # third hinge for strap twist
    dt: float = 5e-4
    fallback_tendon: bool = False  # declared ratcheting-tendon fallback (only if contact fixes fail)
    plate_min: float = float(__import__("os").environ.get("CT_PLATE_MIN", "0"))      # pawl plate half thickness floor (m), grown away from the strap (S3: a 0.045 mm plate
                                  # is tunnelled by the strap body under a > 8 N withdrawal pull outside the rig guide)


def _f(x):
    return f'{x:.9g}'


def _v(*xs):
    return ' '.join(_f(x) for x in xs)


def fine_teeth(p):
    return max(1, min(MAX_FINE_TEETH, round(4e-3 / p['tooth_pitch'])))


# ---------------------------------------------------------------- defaults

def defaults(p, o):
    """Default classes: contact parameters and collision layers.

    Layers (contype/conaffinity bits): 1 = bulk (strap boxes, head walls, environment, grippers); 2 = teeth, which
    only touch the pawl and the slot roof/floor (conaffinity 3) and not each other or the grippers; 4 = locking-face
    inserts, which only touch the pawl (conaffinity 7) and take precedence there (priority 1).
    """
    solref = max(2 * o.dt, 4e-4)
    stiff = o.contact == 'stiff'
    tooth_ref = f'{_f(max(2 * o.dt, 4e-4) if not stiff else 2 * o.dt)} 1'
    tooth_imp = tooth_solimp(o)
    lock_imp = __import__('os').environ.get('CT_LOCK_IMP', LOCK_SOLIMP)
    mu = p['friction']
    return f"""<default>
  <geom solref="{_f(solref)} 1" solimp="0.95 0.99 0.0001" friction="{_f(mu)} 0.005 0.0001" margin="0"/>
  <default class="strap"><geom type="box" contype="1" conaffinity="1" rgba=".92 .92 .88 1"/></default>
  <default class="tooth"><geom type="box" contype="2" conaffinity="0" mass="0" solref="{tooth_ref}" solimp="{tooth_imp}" rgba=".78 .78 .70 1"/></default>
  <default class="lock"><geom type="box" contype="4" conaffinity="0" mass="0" solref="{tooth_ref}" solimp="{lock_imp}" priority="1" rgba=".78 .78 .70 1"/></default>
  <default class="head"><geom type="box" contype="1" conaffinity="3" rgba=".22 .32 .80 1"/></default>
  <default class="pawl"><geom contype="0" conaffinity="7" solref="{tooth_ref}" solimp="{tooth_imp}" rgba=".90 .20 .20 1"/></default>
</default>"""


def tooth_solimp(o):
    """solimp of the tooth and pawl classes (CT_TOOTH_IMP overrides, for probes)."""
    s = '0.99 0.999 0.00005' if o.contact == 'stiff' else '0.95 0.99 0.0001'
    return __import__('os').environ.get('CT_TOOTH_IMP', s)


def option_xml(o, gravity=(0, 0, -9.81)):
    noslip = f' noslip_iterations="{o.noslip}"' if o.noslip else ''
    return (f'<compiler angle="degree" autolimits="true"/>\n'
            f'<option timestep="{_f(o.dt)}" integrator="implicitfast" cone="elliptic" impratio="1" '
            f'gravity="{_v(*gravity)}"{noslip}/>')


# ---------------------------------------------------------------- strap

def _teeth(p, o, length, slots, lead=0):
    """Tooth geoms on the +z face of one segment.

    Spare slots (fewer teeth fit when the pitch is large) become tiny boxes at the segment centre, inside the strap, so
    the geom count does not depend on the sampled pitch. Each sawtooth slot is (post, ramp, locking-face insert, stiff
    chamfer).
    """
    pitch, h, w, t = p['tooth_pitch'], p['tooth_height'], p['strap_width'], p['strap_thickness']
    n = int(round(length / pitch))
    lock = P.fixed('tooth_lock_face') * pitch
    run = pitch - lock
    ramp = math.hypot(run, h)
    beta = math.degrees(math.atan2(h, run))
    nx, nz = h / ramp, run / ramp                       # outward ramp normal
    spare = f'pos="{_v(length / 2, 0, 0)}" size="1e-5 1e-5 1e-5"'
    out = []
    for j in range(slots):
        x0, z_top = j * pitch, t / 2 + h
        if o.teeth == 'rect':
            out.append(f'<geom class="tooth" pos="{_v(x0 + pitch / 2, 0, z_top - h / 2)}" size="{_v(0.3 * pitch, 0.4 * w, h / 2)}"/>'
                       if j < n else f'<geom class="tooth" {spare}/>')
            continue
        if j >= n:
            out.append(f'<geom class="tooth" {spare}/><geom class="tooth" {spare} euler="0 {_f(beta)} 0"/>'
                       f'<geom class="lock" {spare}/><geom class="lock" {spare} euler="0 {_f(beta)} 0"/>')
            continue
        # sawtooth: vertical locking post at the root side, ramp falling toward the tail
        out.append(f'<geom class="tooth" pos="{_v(x0 + lock / 2, 0, z_top - h / 2)}" size="{_v(lock / 2, 0.4 * w, h / 2)}"/>')
        cx, cz = x0 + lock + run / 2, z_top - h / 2         # ramp line midpoint
        out.append(f'<geom class="tooth" pos="{_v(cx - nx * h / 2, 0, cz - nz * h / 2)}" '
                   f'size="{_v(ramp / 2, 0.4 * w, h / 2)}" euler="0 {_f(beta)} 0"/>')
        above = LEAD_ABOVE_TIP if j >= n - lead else LOCK_ABOVE_TIP
        hl = (1 - p['pawl_engagement'] + above) * h / 2
        out.append(f'<geom class="lock" pos="{_v(x0 + lock / 2, 0, t / 2 + hl)}" size="{_v(lock / 2, 0.4 * w, hl)}"/>')
        if j >= n - lead:
            out.append(f'<geom class="lock" {spare} euler="0 {_f(beta)} 0"/>')
            continue
        dz = max(0.0, p['pawl_engagement'] - LOCK_ABOVE_TIP) * h     # tooth top minus insert top
        out.append(f'<geom class="lock" pos="{_v(cx - nx * h / 2, 0, cz - nz * h / 2 - dz)}" '
                   f'size="{_v(ramp / 2, 0.4 * w, h / 2)}" euler="0 {_f(beta)} 0"/>')
    return out


def _joints(p, o, length, name, curl_deg=0.0):
    k_out, k_in, k_tw = P.bending(p, length)
    arm = P.regulariser_armature(k_out, 'strap_joint_frequency_hz')
    c = P.fixed('joint_damping_ratio')
    js = [f'<joint name="{name}_b" type="hinge" axis="0 1 0" stiffness="{_f(k_out)}" damping="{_f(k_out * c)}" '
          f'springyield="{_f(P.yield_deg(p, length))}" springref="{_f(-curl_deg)}" armature="{_f(arm)}"/>',
          f'<joint name="{name}_e" type="hinge" axis="0 0 1" stiffness="{_f(k_in)}" damping="{_f(k_in * c)}" armature="{_f(arm)}"/>']
    if o.twist:
        js.append(f'<joint name="{name}_t" type="hinge" axis="1 0 0" stiffness="{_f(k_tw)}" damping="{_f(k_tw * c)}" armature="{_f(arm)}"/>')
    return ''.join(js)


def strap_segments(p, n_coarse, n_fine, include_taper=True):
    """Segment lengths from the root to the tail (fixed counts; lengths follow pitch and strap length)."""
    pitch = p['tooth_pitch']
    fine = fine_teeth(p) * pitch
    taper = p['tail_taper_length'] if include_taper else 0.0
    segs = [('fine', fine)] * n_fine
    if n_coarse:
        rest = p['strap_length'] - head_dims(p, Options())['length'] - n_fine * fine - taper
        coarse = min(MAX_COARSE_TEETH, max(1, round(rest / n_coarse / pitch))) * pitch  # keeps the pitch continuous
        segs = [('coarse', coarse)] * n_coarse + segs
    if include_taper:
        segs.append(('taper', taper))
    return segs


def strap(p, o, segs, prefix='s', root_joints=True, root_pos=(0, 0, 0), curl_total_deg=0.0):
    """Nested body XML of the chain; the root body sits at root_pos in its parent."""
    w, t, rho = p['strap_width'], p['strap_thickness'], p['density']
    n_fine = sum(1 for kind, _ in segs if kind == 'fine')
    curl = curl_total_deg / n_fine if n_fine else 0.0
    xml, closing, prev = [], [], None
    leads, left = [], (LEAD_IN_TEETH if segs and segs[-1][0] == 'taper' else 0)
    for kind, length in reversed(segs):             # lead-in teeth counted from the tail
        n = 0 if kind == 'taper' else int(round(length / p['tooth_pitch']))
        leads.append(min(left, n))
        left -= leads[-1]
    leads.reverse()
    for i, (kind, length) in enumerate(segs):
        pos = root_pos if i == 0 else (prev, 0, 0)
        name = f'{prefix}{i}'
        body = [f'<body name="{name}" pos="{_v(*pos)}">']
        if i > 0 or root_joints:
            body.append(_joints(p, o, length, name, curl if kind == 'fine' else 0.0))
        if kind == 'taper':
            tt, ww = 0.6 * t, 0.85 * w
            body.append(f'<geom name="{name}" class="strap" pos="{_v(length / 2, 0, -(t - tt) / 2)}" '
                        f'size="{_v(length / 2, ww / 2, tt / 2)}" mass="{_f(rho * ww * tt * length)}"/>')
            body.append(f'<site name="{prefix}_tip" pos="{_v(length, 0, 0)}" size="0.0003"/>')
        else:
            body.append(f'<geom name="{name}" class="strap" pos="{_v(length / 2, 0, 0)}" '
                        f'size="{_v(length / 2, w / 2, t / 2)}" mass="{_f(rho * w * t * length)}"/>')
            body.extend(_teeth(p, o, length, MAX_FINE_TEETH if kind == 'fine' else MAX_COARSE_TEETH, leads[i]))
        xml.append(''.join(body))
        closing.append('</body>')
        prev = length
    return '\n'.join(xml) + ''.join(reversed(closing))


# ---------------------------------------------------------------- head

def head_dims(p, o):
    """Slot and pawl geometry in the channel frame (SI)."""
    w, t, h = p['strap_width'], p['strap_thickness'], p['tooth_height']
    roof_gap = p['slot_roof_clearance'] * o.roof_scale
    hc = t + h + roof_gap                       # slot height
    half_in = w / 2 + p['slot_side_clearance']   # slot half width
    side, floor, roof = p['head_side_wall'], p['head_floor_wall'], P.fixed('head_roof_wall')
    entry = P.fixed('head_entry_length')
    alpha = math.radians(p['pawl_angle'])
    r = min(p['pawl_tip_radius'], 0.9 - p['pawl_engagement']) * h   # tip bottom stays >= 0.1 h above the root
    x_h = entry + 0.5e-3
    z_h = hc + roof / 2
    z_tip = t + h - p['pawl_engagement'] * h       # tip centre on the locking face, below the tooth tops
    arm = (z_h - z_tip) / math.sin(alpha)
    x_tip = x_h + arm * math.cos(alpha)
    window = x_tip + r + 0.3e-3
    depth = window + p['head_exit_length']
    # lift stop: tip just clears a tooth top by 0.05 mm (plus the strap floating up to the roof gap is blocked by the roof)
    s = (z_h - r - (t + h) - 0.05e-3) / arm
    lift = math.degrees(alpha - math.asin(max(-1.0, min(1.0, s))))
    return dict(hc=hc, half_in=half_in, side=side, floor=floor, roof=roof, entry=entry, x_h=x_h, z_h=z_h, arm=arm,
                alpha=alpha, x_tip=x_tip, z_tip=z_tip, r=r, window=window, depth=depth, lift=lift,
                width=2 * (half_in + side), length=floor + hc + roof)


def head_channel(p, o):
    """Slot walls and pawl in the channel frame: (geoms + pawl body XML, dims)."""
    d = head_dims(p, o)
    hc, hi, sw, fl, rf, dep = d['hc'], d['half_in'], d['side'], d['floor'], d['roof'], d['depth']
    W = hi + sw
    g = [f'<geom name="h_floor" class="head" pos="{_v(dep / 2, 0, -fl / 2)}" size="{_v(dep / 2, W, fl / 2)}"/>',
         f'<geom name="h_left" class="head" pos="{_v(dep / 2, hi + sw / 2, hc / 2)}" size="{_v(dep / 2, sw / 2, hc / 2)}"/>',
         f'<geom name="h_right" class="head" pos="{_v(dep / 2, -(hi + sw / 2), hc / 2)}" size="{_v(dep / 2, sw / 2, hc / 2)}"/>',
         f'<geom name="h_roof_in" class="head" pos="{_v(d["entry"] / 2, 0, hc + rf / 2)}" size="{_v(d["entry"] / 2, W, rf / 2)}"/>',
         f'<geom name="h_roof_out" class="head" pos="{_v((d["window"] + dep) / 2, 0, hc + rf / 2)}" '
         f'size="{_v((dep - d["window"]) / 2, W, rf / 2)}"/>']
    kp = p['pawl_stiffness']
    arm_inertia = P.regulariser_armature(kp, 'pawl_joint_frequency_hz')
    lo = -d['lift'] if o.pawl_stop else -50.0
    ca, sa, L, r = math.cos(d['alpha']), math.sin(d['alpha']), d['arm'], d['r']
    tip = (L * ca, 0, -L * sa)
    mass = P.fixed('pawl_mass')
    if o.pawl == 'rod':
        # explicit inertia: a 2 mg rod of a thin tip radius falls below mjMINVAL about its axis
        inertia = mass * L ** 2 / 12
        geoms = (f'<inertial pos="{_v(tip[0] / 2, 0, tip[2] / 2)}" mass="{_f(mass)}" '
                 f'diaginertia="{_v(inertia, inertia, inertia)}"/>'
                 f'<geom name="pawl" class="pawl" type="capsule" fromto="0 0 0 {_v(*tip)}" size="{_f(r)}" mass="0"/>')
    else:
        half_w = 0.4 * p['strap_width']
        plate = max(0.6 * r, o.plate_min)
        up = plate - 0.6 * r                       # shift away from the strap: the lower face stays where it was
        cx, cz = tip[0] / 2 + up * sa, tip[2] / 2 + up * ca
        geoms = (f'<geom name="pawl_plate" class="pawl" type="box" pos="{_v(cx, 0, cz)}" '
                 f'size="{_v(L / 2, half_w, plate)}" euler="0 {_f(math.degrees(d["alpha"]))} 0" mass="{_f(mass / 2)}"/>'
                 f'<geom name="pawl" class="pawl" type="capsule" fromto="{_v(tip[0], -half_w, tip[2])} {_v(tip[0], half_w, tip[2])}" '
                 f'size="{_f(r)}" mass="{_f(mass / 2)}"/>')
    pawl = (f'<body name="pawl" pos="{_v(d["x_h"], 0, d["z_h"])}">'
            f'<joint name="pawl" type="hinge" axis="0 1 0" range="{_f(lo)} 0" solreflimit="{_f(max(2 * o.dt, 4e-4))} 1" '
            f'solimplimit="0.95 0.99 0.001" stiffness="{_f(kp)}" '
            f'springref="{_f(P.fixed("pawl_preload"))}" damping="{_f(kp * 2e-4)}" armature="{_f(arm_inertia)}"/>'
            f'{geoms}<site name="pawl_tip" pos="{_v(*tip)}" size="0.0002"/></body>')
    return '\n'.join(g) + '\n' + pawl + f'\n<site name="slot_exit" pos="{_v(dep, 0, hc / 2)}" size="0.0003"/>', d


# ---------------------------------------------------------------- full tie

def tie_body(p, o, name='tie', pos=(0, 0, 0), quat=(1, 0, 0, 0), free=True):
    """The complete tie as one free body tree (frame T); returns (body XML, info)."""
    channel, d = head_channel(p, o)
    pitch = p['tooth_pitch']
    n_fine = round((P.fixed('fine_length') - P.SPEC['parameters']['tail_taper_length']['nominal'] * 1e-3)
                   / (4 * P.nominal()['tooth_pitch']))
    n_coarse = round((P.nominal()['strap_length'] - P.fixed('fine_length') - head_dims(P.nominal(), o)['length'])
                     / (8 * P.nominal()['tooth_pitch']))
    segs = strap_segments(p, n_coarse, n_fine)
    # channel frame C in T: x_C = -z_T, z_C = +x_T (euler 0 90 0), head centred on T
    cx = -(d['length'] / 2 - d['floor'])
    cz = d['depth'] / 2
    root_x = cx + d['hc'] + d['roof']
    chain = strap(p, o, segs, prefix=f'{name}_s', root_joints=True, root_pos=(root_x, 0, 0),
                  curl_total_deg=p['initial_curl'])
    joint = f'<freejoint name="{name}"/>' if free else ''
    body = (f'<body name="{name}" pos="{_v(*pos)}" quat="{_v(*quat)}">{joint}'
            f'<frame pos="{_v(cx, 0, cz)}" euler="0 90 0">{channel}</frame>{chain}</body>')
    return body, dict(head=d, segments=segs, n_fine=n_fine, n_coarse=n_coarse, pitch=pitch)


def tie_mjcf(p, o=Options()):
    """Standalone MJCF of one free tie lying on a plane (for inspection and the bend/checkpoint checks)."""
    body, info = tie_body(p, o, pos=(0, 0, 0.01))
    return f"""<mujoco model="cable-tie">
{option_xml(o)}
{defaults(p, o)}
<worldbody><light pos="0 0 0.5"/><geom name="floor" type="plane" size="0.3 0.3 0.01" contype="1" conaffinity="3"/>
{body}
</worldbody></mujoco>""", info
