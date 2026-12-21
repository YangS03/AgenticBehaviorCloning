"""Cable tie with a continuous strap: a MuJoCo 2D flex strip (shell bending, bend yield) pinned to a rigid head.

The strap has no teeth and the head has no pawl geometry. The lock is logical (ratchet.py): an abstraction of the pawl.
Frames are those of tie_mjcf.py (tie frame T, channel frame C).

Strip layout: two vertex rows (W - t) apart with collision radius t/2, so the collision shape is the full W x t
section. The shell only spans the rows, so Young's modulus is scaled by W / (W - t) to keep EI = E W t^3 / 12.
"""
import math
import os
from dataclasses import dataclass

import params as P
import tie_mjcf as T

_f, _v = T._f, T._v


@dataclass(frozen=True)
class FlexOptions:
    dt: float = 5e-4
    spacing: float = float(os.environ.get('CT_FLEX_SPACING', '0.0025'))        # column spacing along the strap (m)
    yield_strain: float = float(os.environ.get('CT_FLEX_YIELD', '0.06'))       # bend yield strain (kappa * t / 2)
    damping: float = float(os.environ.get('CT_FLEX_DAMP', '2e-3'))
    impratio: float = float(os.environ.get('CT_FLEX_IMPRATIO', '100'))         # friction creep of the 8 mg vertices ~ 1 / impratio
    friction: float = float(os.environ.get('CT_FLEX_FRICTION', '1.0'))   # strap friction and contact stiffness take priority (2) over the other geom: gripper pads are priority 1 and soft
    tip_taper: float = float(os.environ.get('CT_FLEX_TAPER', '0.012'))         # tip narrows over this length (m), like a real tie's lead-in
    tip_width: float = float(os.environ.get('CT_FLEX_TIP_WIDTH', '0.6'))        # width at the tip / strap width
    pawl: str = 'none'
    roof_scale: float = 1.0
    pawl_stop: bool = True
    plate_min: float = 0.0


def option_xml(o, gravity=(0, 0, -9.81)):
    return (f'<compiler angle="degree" autolimits="true"/>\n'
            f'<option timestep="{_f(o.dt)}" integrator="discrete" cone="elliptic" impratio="{_f(o.impratio)}" gravity="{_v(*gravity)}"/>')


SOLIMP = os.environ.get('CT_FLEX_SOLIMP', '0.95 0.99 0.0001').replace('_', ' ')   # contact impedance of the tie (strap and head)


def columns(length, o):
    return int(round(length / o.spacing)) + 1


def strap_radius(p):
    """Contact radius of the flex vertices: half the thickness, capped so that the two rows stay further apart than
    their own size (a MuJoCo flexcomp condition; only stubby straps, width < 2.1 x thickness, are affected)."""
    return min(p['strap_thickness'] / 2, 0.24 * p['strap_width'])


def strap_flex(p, o, length, name='strap', pos=(0, 0, 0), pin_columns=2):
    """flexcomp XML of a strap of the given length along +x of the parent body, starting at pos; (xml, nx).
    The first pin_columns columns are fixed to the parent body (a clamped root)."""
    w, t = p['strap_width'], p['strap_thickness']
    nx = columns(length, o)
    r = strap_radius(p)
    rows = w - 2 * r
    pins = ' '.join(str(i) for i in range(2 * pin_columns))
    yl = f' yield="0 {_f(o.yield_strain)}"' if o.yield_strain > 0 else ''
    pin = f'<pin id="{pins}"/>' if pin_columns else ''
    return f"""<flexcomp name="{name}" type="grid" dim="2" count="{nx} 2 1" spacing="{_f(length / (nx - 1))} {_f(rows)} 1"
  pos="{_v(pos[0] + length / 2, pos[1], pos[2])}" radius="{_f(r)}" mass="{_f(p['density'] * w * t * length)}" rgba=".92 .92 .88 1">
  {pin}<edge equality="false"/>
  <contact selfcollide="none" priority="2" friction="{_f(o.friction)} 0.005 0.0001" solref="{_f(max(2 * o.dt, 1e-3))} 1" solimp="{SOLIMP}"/>
  <elasticity young="{_f(p['youngs_modulus'] * w / rows)}" poisson="{_f(p['poisson_ratio'])}" thickness="{_f(t)}" damping="{_f(o.damping)}" elastic2d="both"{yl}/>
</flexcomp>""", nx


def head_slot(p, o):
    """Slot walls in the channel frame (no pawl): (geom XML + sites, dims). pawl_ref marks where the pawl tip would be."""
    d = T.head_dims(p, T.Options())
    hc, hi, sw, fl, rf, dep = d['hc'], d['half_in'], d['side'], d['floor'], d['roof'], d['depth']
    W = hi + sw
    g = [f'<geom name="h_floor" class="head" pos="{_v(dep / 2, 0, -fl / 2)}" size="{_v(dep / 2, W, fl / 2)}"/>',
         f'<geom name="h_left" class="head" pos="{_v(dep / 2, hi + sw / 2, hc / 2)}" size="{_v(dep / 2, sw / 2, hc / 2)}"/>',
         f'<geom name="h_right" class="head" pos="{_v(dep / 2, -(hi + sw / 2), hc / 2)}" size="{_v(dep / 2, sw / 2, hc / 2)}"/>',
         f'<geom name="h_roof_in" class="head" pos="{_v(d["entry"] / 2, 0, hc + rf / 2)}" size="{_v(d["entry"] / 2, W, rf / 2)}"/>',
         f'<geom name="h_roof_out" class="head" pos="{_v((d["window"] + dep) / 2, 0, hc + rf / 2)}" '
         f'size="{_v((dep - d["window"]) / 2, W, rf / 2)}"/>',
         # no pawl in the logical-lock model: the roof is closed over the pawl window, or a bent tip escapes through it
         f'<geom name="h_roof_mid" class="head" pos="{_v((d["entry"] + d["window"]) / 2, 0, hc + rf / 2)}" '
         f'size="{_v((d["window"] - d["entry"]) / 2, W, rf / 2)}"/>',
         f'<site name="pawl_tip" pos="{_v(d["x_tip"], 0, hc / 2)}" size="0.0002"/>',
         f'<site name="slot_exit" pos="{_v(dep, 0, hc / 2)}" size="0.0003"/>',
         f'<site name="slot_entry" pos="{_v(0, 0, hc / 2)}" size="0.0003"/>']
    return '\n'.join(g), d


def defaults(p):
    return (f'<default><geom solref="0.001 1" solimp="{SOLIMP}" margin="0"/>'
            f'<default class="head"><geom type="box" contype="1" conaffinity="1" priority="2" friction="{_f(p["friction"])} 0.005 0.0001" '
            f'density="{_f(p["density"])}" rgba=".22 .32 .80 1"/></default></default>')


def add_ratchet_tendons(spec, strap, nx, anchors, solimp='0.9999 0.99999 0.0001', first=2):
    """One limited spatial tendon from each anchor site (per row) to each free strap vertex; returns names (nx, 2), '' = none.
    The limits start inactive (lower 0); ratchet.Ratchet sets them."""
    names = [['', ''] for _ in range(nx)]
    for k in range(first, nx):
        for r in range(2):
            spec.body(f'{strap}_{2 * k + r}').add_site(name=f'{strap}_v{k}_{r}', size=[0.0001, 0, 0])
            tn = spec.add_tendon(name=f'{strap}_rt{k}_{r}', limited=True, range=[0, 10])
            tn.solref_limit = [0.001, 1]
            tn.solimp_limit = [float(v) for v in solimp.split()] + [0.5, 2]
            tn.wrap_site(anchors[r])
            tn.wrap_site(f'{strap}_v{k}_{r}')
            names[k][r] = tn.name
    return names


def tendon_ids(m, names):
    import numpy as np
    return np.array([[m.tendon(n).id if n else -1 for n in row] for row in names])


# ---------------------------------------------------------------- full tie

ANCHOR_X = -0.02          # ratchet tendon anchors: on the slot axis, this far before the entry (channel frame)
ROOT_GAP = 0.0001         # strap surface starts this far outside the head wall
ROOT_COLUMNS = 2          # strap columns joined to the head


def tie_xml(p, o, name='tie', pos=(0, 0, 0), yaw=0.0):
    """World-level XML of the tie lying flat (tie frame T = world yawed by `yaw` rad at pos): a free head body and the
    strap flex next to it. finish() joins them. Returns (xml, info).

    The strap is not pinned to the head: a flex pinned to a free body is integrated on MuJoCo's general articulated
    path (6 x slower here). The first ROOT_COLUMNS columns are joined to the head by connect equalities instead (part
    of the tie, like a moulded joint; nothing joins the tie to a gripper)."""
    slot, d = head_slot(p, o)
    t = p['strap_thickness']
    rows = p['strap_width'] - t
    cx = -(d['length'] / 2 - d['floor'])
    cz = d['depth'] / 2
    root_x = cx + d['hc'] + d['roof'] + t / 2 + ROOT_GAP
    length = p['strap_length'] - d['length'] - t - ROOT_GAP       # vertex line length; the rounded ends add t / 2 each
    c, s = math.cos(yaw), math.sin(yaw)
    quat = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
    fx, nx = strap_flex(p, o, length, name=f'{name}_strap', pos=(0, 0, 0), pin_columns=0)
    fx = fx.replace(f'pos="{_v(length / 2, 0, 0)}"',
                    f'pos="{_v(pos[0] + c * (root_x + length / 2), pos[1] + s * (root_x + length / 2), pos[2])}" quat="{_v(*quat)}"')
    anchors = ''.join(f'<site name="{name}_anchor{r}" pos="{_v(ANCHOR_X, (2 * r - 1) * rows / 2, d["hc"] / 2)}" size="0.0002"/>' for r in range(2))
    head = (f'<body name="{name}" pos="{_v(*pos)}" quat="{_v(*quat)}"><freejoint name="{name}"/>'
            f'<frame pos="{_v(cx, 0, cz)}" quat="0.70710678 0 0.70710678 0">{slot}{anchors}</frame></body>')
    spacing = length / (nx - 1)
    root_local = [(root_x + (i // 2) * spacing, (2 * (i % 2) - 1) * rows / 2, 0.0) for i in range(2 * ROOT_COLUMNS)]
    return head + chr(10) + fx, dict(head=d, nx=nx, options=o, width=p['strap_width'], thickness=t, pitch=p['tooth_pitch'], strap=f'{name}_strap', root_x=root_x, flex_length=length,
                                  spacing=spacing, root_local=root_local,
                                  C=((cx, 0, cz), ((0, 0, 1), (0, 1, 0), (-1, 0, 0))))    # rotation T <- C: columns are the C axes in T (x_C = -z_T, z_C = +x_T)


def tie_mjcf(p, o=FlexOptions()):
    """Standalone MJCF of one free tie lying flat on a plane."""
    body, info = tie_xml(p, o, pos=(0, 0, 0.004))
    return f"""<mujoco model="cable-tie-flex">
{option_xml(o)}
{defaults(p)}
<worldbody><light pos="0 0 0.5"/><geom name="floor" type="plane" size="0.3 0.3 0.01"/>
{body}
</worldbody></mujoco>""", info


def finish(spec, info, name='tie'):
    """Join the strap root to the head and add the ratchet tendons; call on the spec before compile."""
    import mujoco
    for i, q in enumerate(info['root_local']):
        e = spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name=f'{name}_root{i}', name1=name, name2=f'{info["strap"]}_{i}',
                              objtype=mujoco.mjtObj.mjOBJ_BODY)
        e.data[:3] = q
        e.solref = [0.001, 1]
        e.solimp = [0.99, 0.999, 0.0001, 0.5, 2]
    o, nx, t = info.get('options'), info['nx'], info['thickness']
    if o is not None and o.tip_taper > 0 and o.tip_width < 1:      # tapered tip: pull the two vertex rows together
        import numpy as np
        w0 = info['width']
        for k in range(nx):
            u = 1 - (nx - 1 - k) * info['spacing'] / o.tip_taper
            if u <= 0:
                continue
            w = w0 * (1 - u * (1 - o.tip_width))
            a, b = (spec.body(f'{info["strap"]}_{2 * k + r}') for r in range(2))
            pa, pb = np.array(a.pos), np.array(b.pos)
            c, h = (pa + pb) / 2, (pb - pa) / 2 * (w - t) / (w0 - t)
            a.pos, b.pos = c - h, c + h
    info['tendon_names'] = add_ratchet_tendons(spec, info['strap'], info['nx'], (f'{name}_anchor0', f'{name}_anchor1'), first=ROOT_COLUMNS)


def make_ratchet(m, info, p, name='tie'):
    import mujoco
    import numpy as np
    import ratchet as R
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, info['strap'])
    adr = m.flex_vertadr[f]
    cols = adr + np.arange(2 * info['nx']).reshape(info['nx'], 2)
    d = info['head']
    Cm = np.array(info['C'][1], float)
    return R.Ratchet(m, cols, tendon_ids(m, info['tendon_names']), m.body(name).id, (np.array(info['C'][0]), Cm), d['x_tip'], ANCHOR_X,
                     (d['half_in'], d['hc']), p['tooth_pitch'], lead=p['tail_taper_length'])
