"""PHY-02b coupled rest (checks/ars.py runs it on an ARS-03 device lane): the drift of every body between the lane's
initial and final states, split into objects (blocking at the PHY-02 limits), props, held objects (judged in the holding
link's frame) and robot links (reported per robot), with the bodies still moving at the end and the soft-support lines."""
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from ars.agent_workflows_verified.checks.common import V
from ars.agent_workflows_verified.scene_tools.workspace import load_json

LEVEL = "ars"


def _frame(row):
    """(rotation matrix, position) of one ars.rigid-state.v1 body_q row (xyz, xyzw)."""
    x, y, z, w = (float(v) for v in row[3:7])
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return rot, np.asarray(row[:3], float)


def _drift(initial, final):
    """Per body: displacement (m), rotation (deg), finite flag, from ars.rigid-state.v1 body_q (xyzw)."""
    qds = final.get("body_qd") or ()
    out = {}
    for i, (name, q0, q1) in enumerate(zip(initial["body_names"], initial["body_q"], final["body_q"])):
        a, b = np.asarray(q0, float), np.asarray(q1, float)
        finite = bool(np.all(np.isfinite(b)))
        disp = float(np.linalg.norm(b[:3] - a[:3])) if finite else math.inf
        rot = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a[3:], b[3:]))))))) if finite else math.inf
        row = {"displacement_m": disp, "rotation_deg": rot, "finite": finite}
        if i < len(qds) and finite:
            qd = np.asarray(qds[i], float)
            if np.all(np.isfinite(qd)) and len(qd) >= 6:
                row["speed_mps"] = float(np.linalg.norm(qd[:3]))
                row["ang_speed_rps"] = float(np.linalg.norm(qd[3:6]))
        out[name] = row
    return out


def _robot_prefixes(scene):
    """Body-label prefixes ("<robot>/") of the scene's robots."""
    return tuple(f"{r['name']}/" for key in ("robots", "model_robots") for r in scene.get(key) or []
                 if isinstance(r, dict) and isinstance(r.get("name"), str))


def _holder_prefixes(scene):
    """Body-label prefixes of the scene robots given initial_ctrl: robots that may start holding an object."""
    return tuple(f"{r['name']}/" for key in ("robots", "model_robots") for r in scene.get(key) or []
                 if isinstance(r, dict) and isinstance(r.get("name"), str) and r.get("initial_ctrl"))


def creeping(drift, tail, final, robots, skip, vmax):
    """{label: (tail speed, final speed)} of finite bodies other than robot links (`robots` prefixes) and `skip` (held
    objects, bodies already over the limit) still moving at the end of the rest (speed >= vmax) without slowing since the tail state: unstable
    contact, not a settling creep."""
    speeds = lambda state: {n: float(np.linalg.norm(np.asarray(qd, float)[:3])) for n, qd in
                            zip(state.get("body_names") or (), state.get("body_qd") or ())}
    a, b = speeds(tail or {}), speeds(final)
    return {n: (a[n], b[n]) for n, v in drift.items() if v["finite"] and not n.startswith(robots) and n not in skip
            and n in a and n in b and math.isfinite(b[n]) and b[n] >= vmax and b[n] >= .99 * a[n]}


def held_rest(initial, final, names, holders):
    """Per body in `names`: its drift in the frame of the holder-robot link it moved least against (model.held_drift)."""
    from ars.agent_workflows_verified.checks.model import held_drift
    poses = lambda state: {n: _frame(q) for n, q in zip(state["body_names"], state["body_q"])}
    a, b = poses(initial), poses(final)
    links = {n: (a[n], b[n]) for n in a if n.startswith(holders) and n in b}
    return {n: held_drift(a[n], b[n], links) for n in names if n in a and n in b} if links else {}


def rest_drift(drift, prefixes, dmax, rmax, held=None, hmax=None, *,
               prop_entities=None, prop_dmax=None, prop_rmax=None, prop_vmax=None):
    """PHY-02b split: (bodies over the limit, per-robot drift). Objects and scene bodies block at
    displacement_max_m / rotation_max_deg; non-task free props (`prop_entities`) use prop_dmax / prop_rmax (or resting
    speed < prop_vmax within small bounds); robot links never block on drift (no cap) and are reported per robot as the
    largest link drift in mm / deg. A non-finite robot link (diverged) still blocks. An object a robot holds from the
    start (`held`: its drift in the holding link's frame) is judged in that frame at `hmax` / rotation_max_deg: the
    soft grip creeps a little; one slipping out moves away from the hand and still fails."""
    bad, robots = {}, {}
    props = prop_entities or ()
    pdmax = prop_dmax if prop_dmax is not None else dmax
    prmax = prop_rmax if prop_rmax is not None else rmax
    pvmax = prop_vmax or 0.0
    for name, v in drift.items():
        robot = next((p[:-1] for p in prefixes if name.startswith(p)), None)
        if robot is None:
            ent = name.split("/", 1)[0]
            if ent in props and v["finite"]:
                within_prop = v["displacement_m"] < pdmax and v["rotation_deg"] < prmax
                spd, aspd = v.get("speed_mps"), v.get("ang_speed_rps", 0.0)
                at_rest = (pvmax > 0 and spd is not None and spd < pvmax and aspd < 10.0 * pvmax
                           and v["displacement_m"] < 0.01 and v["rotation_deg"] < 5.0)
                if within_prop or at_rest:
                    continue
            if not v["finite"] or v["displacement_m"] >= dmax or v["rotation_deg"] >= rmax:
                h = (held or {}).get(name)
                if not (v["finite"] and h and h["displacement_m"] < hmax and h["rotation_deg"] < rmax):
                    bad[name] = v
            continue
        if not v["finite"]:
            bad[name] = v
            continue
        row = robots.setdefault(robot, {"max_displacement_mm": 0.0, "max_rotation_deg": 0.0, "links": {}})
        row["max_displacement_mm"] = max(row["max_displacement_mm"], v["displacement_m"] * 1e3)
        row["max_rotation_deg"] = max(row["max_rotation_deg"], v["rotation_deg"])
        if v["displacement_m"] >= dmax or v["rotation_deg"] >= rmax:
            row["links"][name] = [round(v["displacement_m"] * 1e3, 2), round(v["rotation_deg"], 2)]
    for row in robots.values():
        row["max_displacement_mm"], row["max_rotation_deg"] = round(row["max_displacement_mm"], 2), round(row["max_rotation_deg"], 2)
        row["links"] = dict(sorted(row["links"].items(), key=lambda kv: -kv[1][0])[:5])
    return bad, robots


def _contacts_text(rows):
    """The deepest penetrating pairs of a `penetration` command answer."""
    pairs = {}
    for row in rows:
        pair = tuple(sorted(row["between"]))
        if row["collision_enabled"] and row["depth_mm"] > 1:
            pairs[pair] = max(pairs.get(pair, 0), row["depth_mm"])
    deepest = sorted(pairs.items(), key=lambda item: -item[1])[:5]
    return "initial penetrating contacts (step 0, >1 mm): " + (
        "; ".join(f"{a} / {b}: {depth:.2f} mm" for (a, b), depth in deepest) or "none")


def _rest_device(devices):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        cuda = next((d for d in devices if d.startswith('cuda')), None)
        if cuda:
            return cuda
    return 'cpu' if 'cpu' in devices else next(iter(devices), None)


def coupled_rest(ctx, runs, steps, retry=None, settled_pose=None, on_rest=None, liquids=None):
    # liquids: {liquid particle entity: seeded spacing (m)}; a caller running inside ARS passes it, else it is read
    # through the candidate probe (checks/task_probe.py)
    device = _rest_device(steps)
    run = runs.get(f"run{steps.get(device)}:{device}", {})
    artifact = run.get('artifact')
    for attempt in range(2):
        if artifact and run['ok']:
            root = Path(artifact)
            try:
                initial = load_json(root/'initial.json')
                if ctx.scene.get('objects') and 'free_root_bodies' not in initial:
                    raise ValueError('rollout lacks free-root body indices')
                path = root/'state.json'
                final = load_json(path if path.is_file() else root/f'state-{steps[device]}.json')
                if (initial.get('free_root_bodies') and (initial.get('particle_spans') or initial.get('rod_spans'))
                        and any('rest_supports' not in state for state in (initial, final))):
                    raise ValueError('rollout lacks coupled support observations')
                break
            except (OSError, ValueError) as error:
                run = dict(error=str(error))
        if not attempt and retry and device and not str(run.get("error", "")).startswith("partial:"):
            ok, parsed, _, err, _ = retry(device, steps[device])
            run = dict(ok=ok, error=(parsed or {}).get('error') or err)
            artifact = (parsed or {}).get('artifact_path')
        else:
            if getattr(ctx, 'run_dir', None):
                with (ctx.run_dir/'stability.log').open('a', encoding='utf-8') as log:
                    print(f"Coupled rest unavailable on {device}: {run.get('error')}", file=log)
            return V('PHY-02b', 'scene', 'n/a', LEVEL)
    drift = _drift(initial, final)
    prefixes = _robot_prefixes(ctx.scene)
    roots = set(initial.get('free_root_bodies', range(len(initial['body_names']))))
    root_counts = Counter(initial['body_names'][i].split('/')[0] for i in roots)
    for idx, (name, a, b) in enumerate(zip(initial['body_names'], initial['body_q'], final['body_q'])):
        row = drift[name]
        row['finite'] &= bool(np.isfinite(a).all())
        if 'body_qd' in final:
            row['finite'] &= bool(np.isfinite(final['body_qd'][idx]).all())
        if row['finite'] and idx not in roots and not name.startswith(prefixes):
            del drift[name]
            continue
        if row['finite']:
            up0, up1 = _frame(a)[0][2], _frame(b)[0][2]
            row['rotation_deg'] = float(np.degrees(np.arccos(np.clip(up0 @ up1, -1, 1))))
    limits = ctx.thresholds['PHY-02']
    holders = _holder_prefixes(ctx.scene)
    held = held_rest(initial, final, drift, holders) if holders else {}
    move, turn, held_move = (2 * limits.get('prop_displacement_max_m', .003), limits.get('prop_rotation_max_deg', 2.),
                             limits.get('held_displacement_max_m', .005))
    bad, robots = rest_drift(drift, prefixes, move, turn, held, held_move)
    from ars.base.process.stability import finding, measured_text, tail_step
    from ars.agent_workflows_verified.checks.coupled_support import liquid_spacings, soft_lines, supports
    tail_index = tail_step(steps[device], ctx.scene.get('control_hz', 50))
    tail_path = root/f"state-{tail_index}.json"
    tail = load_json(tail_path) if tail_path.is_file() else None
    lines, settled, support_rows, found = {}, {}, {}, []
    liquids = liquid_spacings(ctx) if liquids is None else liquids
    authored = {item['name']: item for group in ('objects', 'bodies') for item in ctx.scene.get(group, ())}
    for label, row in bad.items():
        name = label.split('/')[0]
        i = initial['body_names'].index(label)
        x, y, z = initial['body_q'][i][:3]
        if not row['finite']:
            lines[name] = f'{label} has a non-finite pose or velocity: possible initial overlap or unconstrained motion.'
            found.append(finding(name, 'diverges'))
            break
        action = ('tips over' if row['rotation_deg'] > 30 else
                  'falls' if final['body_q'][i][2] < z-.005 else 'slides off')
        start = supports(ctx.scene, initial, i, liquids)
        end = supports(ctx.scene, final, i, liquids)
        shared = start & end
        support_rows[label] = dict(initial=sorted(start), final=sorted(end))
        start_base = min(shared or start, default=None)
        if (tail and end and (shared or not start) and row['rotation_deg'] <= 30
                and row.get('speed_mps', np.inf) < .001 and row.get('ang_speed_rps', np.inf) < .01):
            a, b = np.array(tail['body_q'][i]), np.array(final['body_q'][i])
            if np.linalg.norm(a[:3]-b[:3]) < .0001 and abs(a[3:] @ b[3:]) > np.cos(.0005):
                if settled_pose and name in authored and root_counts[name] == 1:
                    initial_pose = np.array(initial['body_q'][i])
                    settled[name] = settled_pose(initial_pose[:3], np.roll(initial_pose[3:], 1),
                                                 b[:3], np.roll(b[3:], 1), authored[name].get('position', [0,0,0]),
                                                 authored[name].get('quaternion', [0,0,0,1]))
                continue
        slips = label in held and held[label]['displacement_m'] < row['displacement_m']
        judged, allowed = (held[label], held_move) if slips else (row, move)
        if slips:
            cause = f"held object slips from {held[label]['by']}."
        elif start_base and start_base in drift and drift[start_base]['displacement_m'] > .001:
            cause = f'resting on {start_base}, which moves.'
        elif start_base:
            cause = f'unstable contact on {start_base}.'
        else:
            cause = 'no initial support identified.'
        if name not in lines:
            found.append(finding(name, action, ('moved', 1000*judged['displacement_m'], 1000*allowed, 'mm'),
                                 ('turned', judged['rotation_deg'], turn, 'deg')))
            lines[name] = f'{name} {action} near ({x:.2f}, {y:.2f}, {z:.2f}): {cause} It {measured_text(found[-1])}.'
    vmax = limits.get('prop_vel_max_mps', .001)
    for label, (v0, v1) in creeping(drift, tail, final, _robot_prefixes(ctx.scene), set(held) | set(bad), vmax).items():
        if (name := label.split('/')[0]) not in lines:
            found.append(finding(name, 'keeps moving', ('moves', 1000*v1, 1000*vmax, 'mm/s')))
            lines[name] = (f'{label} keeps moving at {v1*1e3:.1f} mm/s at the end of the rest (was {v0*1e3:.1f} mm/s, '
                           f'limit {vmax*1e3:g} mm/s): its speed does not decay.')
    material_lines, kinetic = soft_lines(initial, tail, final, liquids, found)
    lines.update(material_lines)
    shown = list(lines.values())[:8]
    if len(lines) > 8:
        shown.append(f'+{len(lines)-8} more')
    reason = '\n'.join(shown) or None
    if not reason and on_rest:
        on_rest(root)
    invalid = '\n'.join(lines[row['object']] for row in found if row['action'] == 'diverges')
    sample_steps = sorted({0, tail_index, steps[device]}) if tail else [0, steps[device]]
    return V('PHY-02b', 'scene', 'fail' if reason else 'pass', LEVEL, reason=reason,
             measure=dict(device=device, sample_steps=sample_steps, robot_drift=robots, findings=found,
                          horizon_s=steps[device]/ctx.scene.get('control_hz', 50), **({'invalid': invalid} if invalid else {}),
                          supports=support_rows, liquid_rest=kinetic,
                          settled={k:v for k,v in settled.items() if k not in lines}))
