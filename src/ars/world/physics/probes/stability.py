"""Headless rest probe on the rollout's exported rigid model."""
from collections import Counter
from time import monotonic

import mujoco as mj
import numpy as np

from ars.base.process.stability import finding, measured_text
from .settled_pose import settled_pose
from .stability_causes import below, nonfinite, placement, round_body, support_id

GRASP_KINDS = frozenset({'gripper', 'hand', 'suction'})  # the robot channels that can hold an object


def unrepresented(ex):
    """What the native rigid model cannot carry: the particles of the scene's deformables, liquids and granular media
    (other solvers step them, so a support or holder made of them is absent) and each active effect that writes the
    rigid or particle state while stepping (Effect.step_writes, its EffectInfo.writes by default). Empty when a native
    MuJoCo step is the scene's whole physics; otherwise the scene's rest is judged in ARS (the coupled route)."""
    from ars.base.contracts.physics.effects import STEP_STATE
    found = [f'{int(ex.model.particle_count)} particles'] if getattr(ex.model, 'particle_count', 0) else []
    return found + sorted({e.info.name for e in getattr(ex, 'effects', ()) if set(e.step_writes()) & set(STEP_STATE)})


def _descendants(model, root):
    found = {root}
    for body in range(root + 1, model.nbody):  # MuJoCo numbers a parent before its children
        if model.body_parentid[body] in found:
            found.add(body)
    return found


def _coupled_bodies(model):
    """Body pairs tied by an equality: mimic joints, and the loops that close a linkage finger."""
    owner = {int(mj.mjtObj.mjOBJ_BODY): np.arange(model.nbody), int(mj.mjtObj.mjOBJ_SITE): model.site_bodyid,
             int(mj.mjtObj.mjOBJ_JOINT): model.jnt_bodyid}
    for eq, kind, a, b in zip(model.eq_type.tolist(), model.eq_objtype.tolist(), model.eq_obj1id, model.eq_obj2id):
        kind = int(mj.mjtObj.mjOBJ_JOINT) if eq == int(mj.mjtEq.mjEQ_JOINT) else kind  # a joint equality names no object type
        if kind in owner and a >= 0 and b >= 0:
            yield int(owner[kind][a]), int(owner[kind][b])


def gripping_links(model, data, actuators, links):
    """Bodies that can hold an object: what the native `actuators` of one gripper, hand or suction channel move, the
    fingers coupled to them, and the palm that carries the fingers. `links` are the bodies of the robot."""
    probe = mj.MjData(model)
    mj.mj_copyData(probe, model, data)
    mj.mj_forward(model, probe)
    driven, found = set(), set()
    for a in actuators:
        kind, target = model.actuator_trntype[a], model.actuator_trnid[a, 0]
        if kind == mj.mjtTrn.mjTRN_BODY:
            found |= _descendants(model, int(target))
        elif kind == mj.mjtTrn.mjTRN_SITE:
            found |= _descendants(model, int(model.site_bodyid[target]))
        else:
            row = probe.moment_rowadr[a]
            driven |= {int(model.dof_bodyid[d]) for d in probe.moment_colind[row:row + probe.moment_rownnz[a]]}
    below_driven = {b for d in driven for b in _descendants(model, d) - {d}}
    pairs = list(_coupled_bodies(model))
    for body in driven - below_driven:
        fingers = _descendants(model, body)
        palm = int(model.body_parentid[body])
        if palm in links:
            branches = [_descendants(model, c) for c in range(model.nbody) if model.body_parentid[c] == palm and c != palm]
            while more := [b for b in branches if not b <= fingers and any({x, y} & b and {x, y} & fingers for x, y in pairs)]:
                fingers = fingers.union(*more)
            fingers.add(palm)
        found |= fingers
    return found & set(links)


def _holders(ex, rigid, model, data, links, robots):
    """The gripping links of every robot that starts with commanded inputs (`initial_ctrl`)."""
    from ars.world.robots.validation import channel_kind
    native = {int(index): i for i, index in enumerate(rigid.mjc_actuator_to_newton_idx.numpy())
              if rigid.mjc_actuator_ctrl_source.numpy()[i]} if getattr(ex, 'model_bindings', ()) else {}
    found = set()
    for binding in getattr(ex, 'model_bindings', ()):
        own = {b for b, name in links.items() if name == binding.instance}
        if binding.world_id or not getattr(robots.get(binding.instance), 'initial_ctrl', None):
            continue
        semantics = binding.semantics or {}
        grips = [channel.get('actuators', ()) for name, channel in semantics.get('channels', {}).items()
                 if channel_kind(name, channel) in GRASP_KINDS]
        grips += [frame['gripper'] for frame in semantics.get('tcp_frames', {}).values() if frame.get('gripper')]
        for names in grips:
            found |= gripping_links(model, data, [native[binding.actuators[a]] for a in names], own)
    return sorted(found)


def export_rigid(ex, config):
    """The rollout's native rigid model with its start state: every robot as ARS holds it (its actuators at the inputs
    the first step materializes; nothing pinned), every object free, and `unrepresented` naming what it lacks."""
    rigid = getattr(ex.solver, 'rigid', ex.solver)
    model, data = rigid.mj_model, rigid.mj_data
    model.opt.timestep = 1 / (config.control_hz * config.substeps)
    robots = {r.name: r for r in (*config.robots, *config.model_robots)}
    names, links = {}, {}
    labels = {}
    for body, index in enumerate(rigid.mjc_body_to_newton.numpy().reshape(-1)):
        if index < 0:
            continue
        label = str(ex.model.body_label[index])
        name = label.split('/')[0]
        names[body] = name
        if name in robots:
            links[body] = name
        elif model.body_weldid[body]:
            labels[body] = name
    with ex.read_state() as state:
        q = state.joint_q.numpy().copy()
    ex.step()  # materialize the authored actuator commands
    initial = mj.MjData(model)
    initial.ctrl[:] = data.ctrl
    initial.act[:] = data.act
    initial.mocap_pos[:] = data.mocap_pos
    initial.mocap_quat[:] = data.mocap_quat
    starts = ex.model.joint_q_start.numpy()
    for start, end, dest in zip(starts, starts[1:], rigid.mj_q_start.numpy()):
        values = q[start:end]
        if len(values) == 7:
            values = values[[0, 1, 2, 6, 3, 4, 5]]
        elif len(values) == 4:
            values = np.roll(values, 1)
        initial.qpos[dest:dest+len(values)] = values
    holders = _holders(ex, rigid, model, initial, links, robots)
    contact_names = {int(b): str(ex.model.body_label[i]) for b, i in enumerate(
        rigid.mjc_body_to_newton.numpy().reshape(-1)) if b in holders}
    for geom, shape in enumerate(rigid.mjc_geom_to_newton_shape.numpy()[0]):
        if shape >= 0 and not model.geom_bodyid[geom]:
            contact_names[-1-geom] = str(ex.model.shape_label[shape]).split('/')[0]
    return model, initial, labels, dict(contact_names=contact_names, links=links, holders=holders, names=names,
                                        unrepresented=unrepresented(ex))


def _depths(model, data):
    depths = np.zeros(model.nbody)
    contacts = data.contact
    for geoms in (contacts.geom1, contacts.geom2):
        np.maximum.at(depths, model.body_weldid[model.geom_bodyid[geoms]], -contacts.dist)
    return depths


def _support_pairs(model, data):
    contact = data.contact
    geoms = contact.geom
    roots = model.body_rootid[model.geom_bodyid[geoms]]
    external = (roots[:, 0] != roots[:, 1]) & (contact.dist <= contact.includemargin)
    for side, vertical in enumerate((-contact.frame[:, 2], contact.frame[:, 2])):
        rows = external & (vertical >= -.5)
        yield roots[rows, side], geoms[rows, 1-side]


def _supported(model, data):
    supported = np.zeros(model.nbody, dtype=bool)
    for roots, _ in _support_pairs(model, data):
        supported[roots] = True
    return supported


def support_bodies(model, data):
    supports = {}
    for roots, partners in _support_pairs(model, data):
        for root, geom in zip(roots, partners):
            supports.setdefault(root, set()).add(support_id(model, geom))
    return supports


def _finite(data):
    return (all(np.isfinite(value).all() for value in (data.qpos, data.qvel, data.qacc, data.xpos, data.xquat))
            and not any(data.warning[i].number for i in (mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL,
                                                         mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADCTRL)))


def _frames(model, data, bodies, holders):
    """Use contacts on any member to identify the links holding each free root."""
    by_root = {}
    for a, b in model.geom_bodyid[data.contact.geom]:
        for obj, link in ((a, b), (b, a)):
            if link in holders and obj not in holders:
                by_root.setdefault(model.body_rootid[obj], set()).add(int(link))
    candidates = [sorted(by_root.get(model.body_rootid[b], {0})) for b in bodies]
    frames = np.array([row[0] for row in candidates], dtype=int)
    others = [(i, link) for i, row in enumerate(candidates) for link in row[1:]]
    return frames, np.asarray(others, dtype=int).reshape(-1, 2).T


def _poses(data, bodies, frames):
    basis = data.xmat[frames].reshape(-1, 3, 3).transpose(0, 2, 1)
    position = np.einsum('ijk,ik->ij', basis, data.xpos[bodies] - data.xpos[frames])
    rotation = basis @ data.xmat[bodies].reshape(-1, 3, 3)
    return position, rotation[:, 2, :]


def simulate(model, initial, labels, thresholds, penetration, *, links=None, holders=(), names=None, contact_names=None, poses=None, end_positions=None, drop_names=(), horizon, budget=np.inf, cancelled=lambda: False):
    """Judge the rest of `labels` over `horizon` simulated seconds. The verdict (`failure`) and the settled poses come
    from the whole horizon only; when `budget` wall seconds end first, `incomplete` says how far the check got.
    `findings` holds each failing object with its peak values and limits; `invalid` says the physics diverged.
    Free objects are judged in the world frame, those touching a gripping link (`holders`) in that link's frame."""
    model.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_SENSOR
    data = mj.MjData(model)
    mj.mj_copyData(data, model, initial)
    chunks = int(np.ceil(horizon / (8 * model.opt.timestep) - 1e-9))
    names = {**(names or {}), **labels, **(contact_names or {})}
    if not _finite(data):
        divergence = nonfinite(model, data, names, initial)
        return dict(failure=divergence, invalid=divergence, findings=[], robot_drift={}, horizon=0., samples=0, worlds=1, wall=0.)
    mj.mj_forward(model, data)
    free = model.jnt_bodyid[model.jnt_type == mj.mjtJoint.mjJNT_FREE]
    bodies = np.array([b for b in free if b in labels], dtype=int)
    if holders:
        # Close the commanded grip before identifying its contact links.
        mj.mj_step(model, data, nstep=8)
        mj.mj_forward(model, data)
    start = mj.MjData(model)
    mj.mj_copyData(start, model, data)
    frames, (indices, other_links) = _frames(model, data, bodies, holders)
    other_start, _ = _poses(data, bodies[indices], other_links)
    origin, up = _poses(data, bodies, frames)
    world, quat = data.xpos.copy(), data.xquat.copy()
    supported = _supported(model, data)[bodies]
    depth = _depths(model, data)[bodies] if _finite(data) else np.zeros(len(bodies))
    limit = np.where(frames, thresholds.get('held_displacement_max_m', .005),
                     thresholds.get('prop_displacement_max_m', .003))
    angle = np.deg2rad(thresholds.get('prop_rotation_max_deg', 2.))
    dt = 8 * model.opt.timestep
    prev = origin
    prev_speed = prev_angle = np.zeros(len(bodies))
    start_time = data.time
    started = next_poll = monotonic()
    messages = {}
    failed = set()
    disturbed = {}
    initial_pairs = {tuple(sorted(pair)) for pair in model.body_rootid[model.geom_bodyid[start.contact.geom]]}
    last_distance = np.zeros(len(bodies))
    index = {root: i for i, root in enumerate(bodies)}
    divergence = None
    initial_support = support_bodies(model, start)
    quiet = np.zeros(len(bodies))
    max_tilt = np.zeros(len(bodies))
    max_move, max_sink, max_drop = np.zeros((3, len(bodies)))
    can_tip = np.array([not round_body(model, b) for b in bodies], dtype=bool)
    previous_quat = quat[bodies]
    rest_pos, rest_quat = world[bodies].copy(), previous_quat.copy()
    samples = 0
    permanent = set()
    while samples < chunks:
        if monotonic() >= next_poll:
            if cancelled():
                return None
            next_poll = monotonic() + .05
        if monotonic() - started >= budget:
            break
        if failed:
            for _ in range(8):
                mj.mj_step(model, data)
                for a, b in model.body_rootid[model.geom_bodyid[data.contact.geom]]:
                    if tuple(sorted((a, b))) in initial_pairs:
                        continue
                    for source, target in ((a, b), (b, a)):
                        if source not in failed or target in failed or target in disturbed or target not in index:
                            continue
                        j = index[target]
                        if last_distance[j] < .001 and prev_speed[j] < .001:
                            disturbed[target] = disturbed.get(source, source)
        else:
            mj.mj_step(model, data, nstep=8)
        if not _finite(data):
            divergence = nonfinite(model, data, names, start)
            break
        samples += 1
        p, axis = _poses(data, bodies, frames)
        delta = p - origin
        distance = np.linalg.norm(delta, axis=1)
        speed = np.linalg.norm(p-prev, axis=1) / dt
        tilt = np.arccos(np.clip((axis * up).sum(axis=1), -1, 1))
        tilt = np.where(can_tip, tilt, 0.)
        max_tilt = np.maximum(max_tilt, tilt)
        max_move = np.maximum(max_move, distance)
        max_drop = np.maximum(max_drop, -delta[:, 2])
        current_quat = data.xquat[bodies].copy()
        angular = 2*np.arccos(np.clip(abs((current_quat * previous_quat).sum(axis=1)), 0, 1))/dt
        previous_quat = current_quat
        previous_quiet = quiet
        quiet = np.where((speed < .001) & (angular < .01), quiet + dt, 0.)
        reached_rest = (previous_quiet < .1) & (quiet >= .1)
        rest_pos[reached_rest] = data.xpos[bodies[reached_rest]]
        rest_quat[reached_rest] = current_quat[reached_rest]
        tipping = (frames == 0) & (tilt > angle) & ((tilt - prev_angle) / dt > .01)
        off_support = supported & (delta[:, 2] < -penetration) & (frames == 0)
        if off_support.any():
            off_support &= ~_supported(model, data)[bodies]
        moving = (speed >= thresholds.get('prop_vel_max_mps', .001)) & (speed >= .99 * prev_speed)
        sliding = (distance >= limit) & (moving | (distance >= 2 * limit) | (frames != 0))
        if len(indices) and sliding[indices].any():
            other, _ = _poses(data, bodies[indices], other_links)
            within_grip = np.linalg.norm(other-other_start, axis=1) < limit[indices]
            sliding[indices[within_grip]] = False
        sink = _depths(model, data)[bodies] - depth
        max_sink = np.maximum(max_sink, sink)
        sinking = sink >= penetration
        for i in np.flatnonzero((frames != 0) & sliding):
            permanent.add(bodies[i])
        for i in np.flatnonzero(tipping | sliding | sinking | off_support):
            body = bodies[i]
            if body in messages:
                continue
            failed.add(body)
            action = ('sinks' if sinking[i] else 'tips over' if tipping[i] or (not frames[i] and tilt[i] > np.deg2rad(thresholds['rotation_max_deg']) / 2) else
                      'falls' if off_support[i] or -delta[i, 2] >= limit[i] else 'slides off')
            x, y, z = world[bodies[i]]
            cause = placement(model, start, data, body, frames[i], names, penetration)
            messages[body] = (action, f'({x:.2f}, {y:.2f}, {z:.2f}): {cause}')
        last_distance = distance
        prev, prev_speed, prev_angle = p, speed, tilt
    incomplete = divergence is None and samples < chunks
    root_counts = Counter(labels[b] for b in bodies)
    baked = {}
    final_support = support_bodies(model, data)
    final_depth = _depths(model, data)
    for i, body in enumerate(bodies):
        name = labels[body]
        if divergence or frames[i] or body in permanent:
            continue
        supports = final_support.get(body, set())
        initial_bases = initial_support.get(body, set())
        travel = np.linalg.norm(data.xpos[body]-world[body])
        if not initial_bases and travel > .05:
            geom = below(model, start, body)
            if geom >= 0 and (name in drop_names or model.geom_type[geom] != mj.mjtGeom.mjGEOM_PLANE):
                initial_bases = {support_id(model, geom)}
        caught = supports & initial_bases
        if (not supports or (initial_bases and not caught) or (not caught and travel > .05)
                or max_tilt[i] > np.deg2rad(30) or quiet[i] < .1
                or np.linalg.norm(data.xpos[body]-rest_pos[i]) > .0005
                or abs(data.xquat[body] @ rest_quat[i]) < np.cos(np.deg2rad(.25)/2)
                or final_depth[body] - depth[i] >= penetration or depth[i] >= penetration):
            continue
        messages.pop(body, None)
        if poses and name in poses and root_counts[name] == 1 and (
                np.linalg.norm(rest_pos[i]-world[body]) >= .0005 or
                abs(rest_quat[i] @ quat[body]) < np.cos(np.deg2rad(.25)/2)):
            baked[name] = settled_pose(world[body], quat[body], rest_pos[i], rest_quat[i], *poses[name])
    for i in np.flatnonzero(max_tilt > np.deg2rad(30)):
        body = bodies[i]
        if body in messages and not frames[i]:
            messages[body] = ('tips over', messages[body][1])
    for target, source in disturbed.items():
        if source in messages:
            messages.pop(target, None)
            baked.pop(labels[target], None)
    drift = {}
    for b, name in (links or {}).items():
        row = drift.setdefault(name, dict(max_displacement_mm=0., max_rotation_deg=0.))
        row['max_displacement_mm'] = max(row['max_displacement_mm'], 1000 * np.linalg.norm(data.xpos[b]-world[b]))
        rot = np.rad2deg(2*np.arccos(np.clip(abs(quat[b] @ data.xquat[b]), 0, 1)))
        row['max_rotation_deg'] = max(row['max_rotation_deg'], rot)
    if end_positions is not None:
        for b in bodies:
            if np.isfinite(data.xpos[b]).all():
                end_positions.setdefault(labels[b], data.xpos[b].tolist())
    lines = [divergence] if divergence else []
    findings = []
    for body, (action, where) in messages.items():
        i = index[body]
        row = finding(labels[body], action, ('moved', 1000*max_move[i], 1000*limit[i], 'mm'),
                      *([('turned', np.rad2deg(max_tilt[i]), np.rad2deg(angle), 'deg')] if not frames[i] else []),
                      ('sank', 1000*max_sink[i], 1000*penetration, 'mm'))
        if not row['measures']:  # it left its support before it moved past the limit
            row = finding(labels[body], action, ('fell', 1000*max_drop[i], 1000*penetration, 'mm'))
        findings.append(row)
        lines.append(f'{labels[body]} {action} near {where} It {measured_text(row)}.')
    if len(lines) > 8:
        lines = lines[:8] + [f'+{len(lines)-8} more']
    failure = '\n'.join(lines) or None
    if incomplete:
        reached = (f'rest check incomplete: {data.time-start_time:.2f} of {horizon:.2f} simulated seconds in '
                   f'{budget:g} s of wall time')
        return dict(failure=None, incomplete=reached + (f'; seen so far:\n{failure}' if failure else ''), robot_drift=drift,
                    findings=findings, settled={}, horizon=data.time-start_time, samples=samples, worlds=1, wall=monotonic()-started)
    return dict(failure=failure, **({'invalid': divergence} if divergence else {}), findings=findings, robot_drift=drift, settled=baked,
                horizon=data.time-start_time, samples=samples, worlds=1, wall=monotonic()-started)
