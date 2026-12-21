"""ART-16: the behaviour sidecar's declared mechanisms behave as declared, and linear joint couplings are declared.

Each gear, detent, ratchet, lock and friction_hold gets an automatic load test on the joint's own degree of freedom
(a generalised force: N on a slide, N m on a hinge). The tests run in plain MuJoCo on the objects only, with
contacts off and gravity off (friction_hold's own-weight test keeps gravity). The sidecar's couplings, hold friction,
drives and mechanism run time are compiled as ARS does (ars.base.contracts.physics.mechanisms: add_behavior_constraints,
add_behavior_drives, NativeMechanisms). Welds, connects and behaviour script forces are not applied.
"""
import math

import mujoco

from ars.agent_workflows_verified.checks.common import V
from ars.agent_workflows_verified.checks.model import HINGE, ObjectModel, WorldIndex, world_spec

LEVEL = "model"
KEYS = ("load_s", "settle_s", "rest_s", "travel_max_m", "travel_max_deg", "drive_load_n", "drive_load_nm",
        "drive_travel_m", "drive_travel_deg", "ratio_rel_tol", "detent_tol_frac")


def sidecar(ctx):
    """The scene's behaviour sidecar without script and look (checks run no scripts), or an empty one."""
    from ars.base.contracts.scene.behavior import ObjectBehavior
    from ars.base.contracts.scene.repo import resolve_reference
    value = ctx.scene.get("behavior")
    if value is None:
        return ObjectBehavior()
    if isinstance(value, str):
        from ars.agent_workflows_verified.scene_tools.workspace import load_json
        value = load_json(resolve_reference(ctx.ws.scene_json.parent, value))
    return ObjectBehavior.from_dict({k: v for k, v in value.items() if k not in ("script", "look")})


class Rig:
    """The objects compiled with the sidecar's couplings and mechanisms, started closed (plus `qpos` overrides)."""

    def __init__(self, ctx, behavior, qpos=None, states=None, gravity=False):
        from ars.base.contracts.scene.behavior import ObjectBehavior
        from ars.base.contracts.physics.mechanisms import NativeMechanisms, add_behavior_constraints, add_behavior_drives
        rig = ObjectBehavior(state=behavior.state, drives=behavior.velocity_drives, mechanisms=behavior.mechanisms,
                             constraints=[c for c in behavior.constraints if c.type in ("joint", "screw", "gear")])
        spec = world_spec(ctx, ground=False)
        add_behavior_constraints(spec, rig)
        m = spec.compile()
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        if not gravity:
            m.opt.gravity[:] = 0
        self.substeps, self.hz = int(ctx.scene.get("substeps", 4)), float(ctx.scene.get("control_hz", 50))
        m.opt.timestep = 1.0 / (self.hz * self.substeps)
        self.m, self.d = m, mujoco.MjData(m)
        for o in ctx.objects:
            om = ObjectModel(o)
            WorldIndex(m, o).set_state(self.d, om, om.state("closed"))
        for name, value in (qpos or {}).items():
            self.d.qpos[m.jnt_qposadr[self.id(name)]] = value
        mujoco.mj_forward(m, self.d)
        springs = add_behavior_drives(m, self.d, rig)
        self.mech = NativeMechanisms(m, self.d, rig, springs) if rig.velocity_drives or any(x.type in ("detent", "ratchet", "lock") for x in rig.mechanisms) else None
        if self.mech is not None:
            self.mech.states.update(states or {})
            self.mech(self.d)

    def id(self, name):
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise KeyError(name)
        return j

    def q(self, name):
        return float(self.d.qpos[self.m.jnt_qposadr[self.id(name)]])

    def run(self, seconds, load=None, watch=None, until=None):
        """Control steps for `seconds` with a generalised `load` {joint: N or N m}; returns the `watch` joint's
        positions after each step, stopping early once until(q) holds."""
        m, d, seen = self.m, self.d, []
        for _ in range(max(1, round(seconds * self.hz))):
            d.qfrc_applied[:] = 0
            for name, force in (load or {}).items():
                d.qfrc_applied[m.jnt_dofadr[self.id(name)]] = force
            for _ in range(self.substeps):
                mujoco.mj_step(m, d)
            if self.mech is not None:
                self.mech(d)
            if watch:
                seen.append(self.q(watch))
                if until is not None and until(seen[-1]):
                    break
        d.qfrc_applied[:] = 0
        return seen


def _units(rig, name, th):
    """(hinge?, travel tolerance, drive load, drive travel) for a joint, in its own units."""
    hinge = int(rig.m.jnt_type[rig.id(name)]) == HINGE
    if hinge:
        return True, math.radians(th["travel_max_deg"]), th["drive_load_nm"], math.radians(th["drive_travel_deg"])
    return False, th["travel_max_m"], th["drive_load_n"], th["drive_travel_m"]


def _room(rig, name, sign):
    """Free travel from the current position to the joint's range end in direction `sign` (inf when unlimited)."""
    j = rig.id(name)
    if not rig.m.jnt_limited[j]:
        return math.inf
    lower, upper = rig.m.jnt_range[j]
    return upper - rig.q(name) if sign > 0 else rig.q(name) - lower


def _when(ctx, behavior, m, engaged):
    """qpos / states overrides that make `when` hold (engaged) or not."""
    w = m.when
    above = "above" in w
    value = w["above"] if above else w["below"]
    side = 1 if above == engaged else -1
    if "state" in w:
        return {}, {w["state"]: value + side}
    probe = Rig(ctx, behavior)
    j = probe.id(w["joint"])
    margin = 0.1
    if probe.m.jnt_limited[j]:
        lower, upper = probe.m.jnt_range[j]
        margin = min(margin, 0.5 * ((upper - value) if side > 0 else (value - lower)))
        if margin <= 0:
            raise ValueError(f"{m.id}: when {w} cannot {'hold' if engaged else 'fail'} inside {w['joint']}'s range "
                             f"[{lower:.4g}, {upper:.4g}]")
    return {w["joint"]: value + side * margin}, {}


def gear_check(ctx, behavior, c, th):
    rig = Rig(ctx, behavior)
    hinge, tol, load, travel = _units(rig, c.driver, th)
    sign = 1 if _room(rig, c.driver, 1) >= _room(rig, c.driver, -1) else -1
    a0, b0 = rig.q(c.driver), rig.q(c.driven)
    extra = 2 * c.hold_force * abs(c.ratio) if c.self_locking else 0.0
    rig.run(th["load_s"], {c.driver: sign * (load + extra)}, watch=c.driver, until=lambda q: abs(q - a0) >= travel)
    rig.run(th["settle_s"])  # released: a soft equality lags while the load accelerates the pair, not at rest
    da, db = rig.q(c.driver) - a0, rig.q(c.driven) - b0
    measure = {"type": "gear", "driver": c.driver, "driven": c.driven, "ratio": c.ratio, "driver_travel": round(da, 5),
               "driven_travel": round(db, 5), "self_locking": c.self_locking}
    problems = []
    if abs(da) < travel / 4:
        problems.append(f"a {load + extra:g} {'N m' if hinge else 'N'} load on the driver {c.driver} turns it only {da:.4f}: "
                        "the gear is too stiff (hold_force too high or a joint friction or limit blocks it)")
    else:
        measured = db / da
        measure["measured_ratio"] = round(measured, 5)
        if abs(measured - c.ratio) > th["ratio_rel_tol"] * abs(c.ratio):
            problems.append(f"{c.driven} moves {measured:.4g} per unit of {c.driver}, declared ratio {c.ratio:g}: a joint limit "
                            "or another coupling fights the gear, or the coupling is too soft (raise solref stiffness)")
    if c.self_locking:
        rig = Rig(ctx, behavior)
        b0 = rig.q(c.driven)
        seen = rig.run(th["load_s"], {c.driven: 0.5 * c.hold_force}, watch=c.driven)
        held = max(abs(q - b0) for q in seen)
        measure["half_hold_travel"] = round(held, 5)
        tol_driven = _units(rig, c.driven, th)[1]
        if held > tol_driven:
            problems.append(f"half the hold force ({0.5 * c.hold_force:g}) on {c.driven} moves it {held:.4f}: the worm does not "
                            "self-lock as declared")
    return measure, problems


def detent_check(ctx, behavior, m, th):
    probe = Rig(ctx, behavior)
    hinge, tol, _, _ = _units(probe, m.joint, th)
    start = m.nearest(probe.q(m.joint))
    neighbours = ([start + m.pitch, start - m.pitch] if m.pitch is not None else
                  [p for p in m.positions if p != start])
    lower, upper = probe.m.jnt_range[probe.id(m.joint)] if probe.m.jnt_limited[probe.id(m.joint)] else (-math.inf, math.inf)
    start_ok = lower - 1e-9 <= start <= upper + 1e-9
    neighbours = sorted((p for p in neighbours if lower - 1e-9 <= p <= upper + 1e-9), key=lambda p: abs(p - start))
    measure = {"type": "detent", "joint": m.joint, "start": round(start, 5), "hold_force": m.hold_force}
    if not start_ok or not neighbours:
        return measure, [f"{m.joint}: fewer than two click positions inside the joint range"]
    near = neighbours[0]
    sign = 1 if near > start else -1
    click = th["detent_tol_frac"] * m.spacing()
    problems = []
    rig = Rig(ctx, behavior, qpos={m.joint: start})
    seen = rig.run(th["load_s"], {m.joint: sign * 0.5 * m.hold_force}, watch=m.joint)
    rig.run(th["settle_s"])
    measure["half_hold_excursion"] = round(max(abs(q - start) for q in seen), 5)
    measure["half_hold_end"] = round(rig.q(m.joint) - start, 5)
    if abs(rig.q(m.joint) - start) > click:
        problems.append(f"half the hold force ({0.5 * m.hold_force:g}) moves {m.joint} out of its click at {start:.4g} "
                        f"(ends {rig.q(m.joint) - start:+.4f} away): the joint's friction, a spring or a coupling outweighs the detent")
    rig = Rig(ctx, behavior, qpos={m.joint: start})
    half = 0.5 * abs(near - start)
    seen = rig.run(th["load_s"], {m.joint: sign * 2 * m.hold_force}, watch=m.joint, until=lambda q: abs(q - start) > half)
    rig.run(th["settle_s"])
    end = rig.q(m.joint)
    measure["click_end"] = round(end, 5)
    if abs(end - near) > click:
        problems.append(f"twice the hold force ({2 * m.hold_force:g}) pushed {m.joint} from {start:.4g} toward {near:.4g} but it "
                        f"settles at {end:.4g}: the joint's friction or damping is larger than the detent's hold force")
    return measure, problems


def ratchet_check(ctx, behavior, m, th):
    probe = Rig(ctx, behavior)
    hinge, tol, load, _ = _units(probe, m.joint, th)
    d = m.direction
    measure = {"type": "ratchet", "joint": m.joint, "direction": d, "pitch": m.pitch}
    if _room(probe, m.joint, d) < 1.5 * m.pitch:
        return measure, [f"{m.joint}: less than 1.5 teeth of travel in the free direction from the closed state"]
    on_q, on_states = _when(ctx, behavior, m, True) if m.when else ({}, {})
    rig = Rig(ctx, behavior, qpos=on_q, states=on_states)
    q0 = rig.q(m.joint)
    rig.run(th["load_s"], {m.joint: d * load}, watch=m.joint, until=lambda q: d * (q - q0) >= 1.5 * m.pitch)
    rig.run(th["settle_s"])  # at rest on a tooth before loading it back
    forward = d * (rig.q(m.joint) - q0)
    top = rig.q(m.joint)
    rig.run(th["load_s"], {m.joint: -d * load})
    rig.run(th["settle_s"])  # where it rests: a light part pressed into a stop bounces and chatters while loaded
    back = d * (top - rig.q(m.joint))
    measure.update(forward=round(forward, 5), back=round(back, 5))
    problems = []
    if forward < m.pitch:
        problems.append(f"{load:g} in the free direction moves {m.joint} only {forward:.4f}, less than one tooth ({m.pitch:g})")
    if back > m.pitch + tol:
        problems.append(f"{load:g} against the ratchet moves {m.joint} back {back:.4f}, more than one tooth: the pawl does not hold")
    if m.when:
        off_q, off_states = _when(ctx, behavior, m, False)
        rig = Rig(ctx, behavior, qpos={**off_q, m.joint: top}, states=off_states)
        rig.run(th["load_s"], {m.joint: -d * load})
        released = d * (top - rig.q(m.joint))
        measure["released_back"] = round(released, 5)
        if released <= m.pitch:
            problems.append(f"with the pawl lifted ({m.when}) {load:g} moves {m.joint} back only {released:.4f}: it does not release")
    return measure, problems


def hold_check(ctx, behavior, m, th):
    """lock (engaged and released) and friction_hold: half the hold force holds, twice it moves."""
    on_q, on_states = _when(ctx, behavior, m, True) if m.when else ({}, {})
    probe = Rig(ctx, behavior, qpos=on_q, states=on_states)
    hinge, tol, _, _ = _units(probe, m.joint, th)
    sign = 1 if _room(probe, m.joint, 1) >= _room(probe, m.joint, -1) else -1
    measure = {"type": m.type, "joint": m.joint, "hold_force": m.hold_force}
    problems = []

    def travel(force, qpos, states):
        rig = Rig(ctx, behavior, qpos=qpos, states=states)
        q0 = rig.q(m.joint)
        return max(abs(q - q0) for q in rig.run(th["load_s"], {m.joint: sign * force}, watch=m.joint))

    held, moved = travel(0.5 * m.hold_force, on_q, on_states), travel(2 * m.hold_force, on_q, on_states)
    measure.update(half_hold_travel=round(held, 5), double_hold_travel=round(moved, 5))
    if held > tol:
        problems.append(f"half the hold force ({0.5 * m.hold_force:g}) moves {m.joint} {held:.4f}: it does not hold as declared")
    if moved <= tol:
        problems.append(f"twice the hold force ({2 * m.hold_force:g}) does not move {m.joint}: something else holds it "
                        "(a larger MJCF frictionloss, a coupling or a limit), so the declared hold force is wrong")
    if m.type == "lock":
        off_q, off_states = _when(ctx, behavior, m, False)
        free = travel(0.5 * m.hold_force, off_q, off_states)
        measure["released_travel"] = round(free, 5)
        if free <= tol:
            problems.append(f"released ({m.when} not met), half the hold force still does not move {m.joint}: the lock does not "
                            "release (the joint's own frictionloss is too high)")
    else:
        rig = Rig(ctx, behavior, gravity=True)
        q0 = rig.q(m.joint)
        drift = max(abs(q - q0) for q in rig.run(th["rest_s"], watch=m.joint))
        measure["gravity_drift"] = round(drift, 5)
        if drift > tol:
            problems.append(f"{m.joint} sags {drift:.4f} under its own weight in {th['rest_s']:g} s: raise hold_force above the "
                            "gravity load")
    return measure, problems


def lookalike(rig, c):
    """(slack?, suggestion) for a plain linear joint coupling q1 = c1 q2 without offset, or None. MuJoCo softens the
    row by both joints' inverse weights without scaling by c1, so |c1| < 1 leaves the pair nearly uncoupled; gear and
    screw write the large coefficient."""
    c0, c1, *rest = c.polycoef
    if c0 or any(rest) or c1 == 0:
        return None
    kinds = ["hinge" if int(rig.m.jnt_type[rig.id(n)]) == HINGE else "slide" for n in (c.joint1, c.joint2)]
    if kinds == ["slide", "hinge"]:
        advice = (f"declare type screw (driver {c.joint2}, driven {c.joint1}, lead {2 * math.pi * c1:.4g} m per turn, "
                  f"self-locking) or gear (ratio {c1:.4g} m/rad, a back-drivable rack)")
    else:
        advice = f"declare type gear (driver {c.joint2}, driven {c.joint1}, ratio {c1:.4g}); a worm adds self_locking and hold_force"
    return abs(c1) < 1, advice


def mechanism_checks(ctx):
    th = {k: ctx.th("ART-16", k) for k in KEYS}
    behavior = sidecar(ctx)
    out, seen = [], set()
    probe = None
    rows = [c for c in behavior.constraints if c.type in ("gear", "joint")] + list(behavior.mechanisms)
    for row in rows:
        kind = row.type
        target = row.driven if kind == "gear" else row.joint1 if kind == "joint" else row.joint
        seen.add(target.split("/", 1)[0])
        try:
            if probe is None:
                probe = Rig(ctx, behavior)
            if kind == "joint":
                found = lookalike(probe, row)
                if found is None:
                    out.append(V("ART-16", target, "n/a", LEVEL, reason=f"coupling {row.id} is not a linear coupling without offset"))
                    continue
                slack, advice = found
                why = (f"coupling {row.id} keeps {row.joint1} = {row.polycoef[1]:.4g} x {row.joint2}: written on the small side it is "
                       f"nearly slack" if slack else f"coupling {row.id} is a gear or screw in all but name")
                out.append(V("ART-16", target, "fail" if slack else "pass", LEVEL, threshold=th, reason=f"{why}; {advice}",
                             measure={"type": "joint", "coupling": row.id, "slack": slack}))
                continue
            check = dict(gear=gear_check, detent=detent_check, ratchet=ratchet_check, lock=hold_check, friction_hold=hold_check)[kind]
            measure, problems = check(ctx, behavior, row, th)
        except KeyError as exc:
            out.append(V("ART-16", target, "unknown", LEVEL, reason=f"{kind} {row.id}: joint {exc} not found among the scene objects"))
            continue
        except ValueError as exc:
            out.append(V("ART-16", target, "fail", LEVEL, measure={"type": kind, "id": row.id}, threshold=th, reason=str(exc)))
            continue
        measure["id"] = row.id
        out.append(V("ART-16", target, "fail" if problems else "pass", LEVEL, measure=measure, threshold=th,
                     reason="; ".join(problems) or None))
    for obj in ctx.objects:
        if obj.name not in seen:
            out.append(V("ART-16", obj.name, "n/a", LEVEL, reason="no gear, detent, ratchet, lock, friction_hold or linear joint coupling"))
    return out
