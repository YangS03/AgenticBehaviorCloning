"""Read-only joint angles, joint torques and servo setpoints of robot instances from the MuJoCo solver data.

Serves Newton ``SolverMuJoCo`` on both backends (MuJoCo C on CPU, MuJoCo-Warp on CUDA), also when it is the rigid
part of ``OneWay`` or the FBA coupler. Joint torque includes actuator generalized force and passive gravity compensation (N*m on hinge
DOFs, N on slide DOFs) and actuator forces the solver computed for the last physics substep, i.e. at the start of that
substep's integration (one substep, 1/(control_hz*substeps) s, before the published pose). Nothing is added to the
step: on CUDA device arrays are copied at read time, on CPU the solver's own ``MjData`` is read; the solver's data
is never written. No motor current is reported here: a robot whose
scene entry sets ``motor_model`` has one, read by the `motors` command and the watch kind `motor`.
"""
from ars.base.contracts.robots.actuation import position_law
from ars.base.sim.solvers import mujoco_solver

SCHEMA = 'ars.joint-torques.v1'


def limited_actuator(execution, instance, name):
    """Resolve a native actuator with a declared effort range in a single world."""
    import numpy as np
    rigid = mujoco_solver(execution.solver)
    if rigid is None or execution.model.world_count>1:
        raise ValueError('actuator effort limits require a single-world MuJoCo solver')
    binding = next((b for b in execution.model_bindings if b.instance==instance),None)
    if binding is None or name not in binding.actuators:raise ValueError('unknown actuator: '+name)
    source = rigid.mjc_actuator_ctrl_source.numpy()
    mapping = rigid.mjc_actuator_to_newton_idx.numpy()
    indices = np.flatnonzero((source==1) & (mapping==binding.actuators[name]))
    if len(indices)!=1 or not rigid.mj_model.actuator_forcelimited[indices[0]]:
        raise ValueError('actuator has no individual native effort limit: '+name)
    return rigid,int(indices[0])


def joint_effort_range(m, joint, unlimited=None):
    """(lower, upper) generalized force MuJoCo lets actuation apply to `joint` of MjModel `m` (N*m hinge, N slide), or
    None when nothing limits it. MuJoCo clamps each actuator's force to its forcerange, scales it by the gear of its
    transmission, and clamps the summed actuator force on the joint to the joint's actuatorfrcrange: both clamps apply,
    so the range is their intersection. Actuators driving the joint directly (joint or jointinparent transmission) are
    summed and bound the joint only when every one of them is force-limited; other transmissions are not counted.
    unlimited: a magnitude that marks a joint range as undeclared (Newton's SolverMuJoCo limits every joint at its
    default effort limit, 1e6, whether or not the model declared one)."""
    import mujoco
    import numpy as np
    direct = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    actuators = [a for a in range(m.nu) if int(m.actuator_trntype[a]) in direct and int(m.actuator_trnid[a, 0]) == joint]
    lower, upper = -np.inf, np.inf
    if actuators and all(m.actuator_forcelimited[a] for a in actuators):
        ranges = np.sort([m.actuator_gear[a, 0] * m.actuator_forcerange[a] for a in actuators], axis=1)
        lower, upper = ranges.sum(axis=0)
    declared = m.jnt_actfrclimited[joint] and not (unlimited is not None and np.all(np.abs(m.jnt_actfrcrange[joint]) >= unlimited))
    if declared:
        lower, upper = max(lower, m.jnt_actfrcrange[joint, 0]), min(upper, m.jnt_actfrcrange[joint, 1])
    return None if np.isinf(lower) and np.isinf(upper) else (float(lower), float(upper))


def _arrays(rigid):
    """(qfrc_actuator, actuator_force, actuator_length, ctrl) of world 0 as host arrays."""
    if rigid.use_mujoco_cpu:
        d = rigid.mj_data
        return d.qfrc_actuator, d.actuator_force, d.actuator_length, d.ctrl
    d = rigid.mjw_data
    return tuple(getattr(d, name).numpy()[0] for name in ('qfrc_actuator', 'actuator_force', 'actuator_length', 'ctrl'))


def read_joint_torques(execution, state):
    """ars.joint-torques.v1 of a single-world execution. Caller holds the owner/device lock (``execution.read_state()``)."""
    import mujoco
    import newton
    model = execution.model
    rigid = mujoco_solver(execution.solver)
    result = dict(schema=SCHEMA, generation=execution.generation, step=execution.step_count, time_s=execution.sim_time,
                  units=dict(q='rad (hinge) / m (slide)', tau='N*m (hinge) / N (slide)', force='actuator units: N*m, N'),
                  current='not here; with motor_model on: watch kind motor')
    if rigid is None:
        result.update(available=False, reason=f'joint torques need the MuJoCo solver; this scene uses {execution.config.solver!r}')
        return result
    if getattr(execution, 'layout', None) is not None:
        raise ValueError('joint torque readout supports a single world')
    m = rigid.mj_model
    qfrc, force, length, ctrl = _arrays(rigid)
    if m.ngravcomp:
        gravcomp = rigid.mj_data.qfrc_gravcomp if rigid.use_mujoco_cpu else rigid.mjw_data.qfrc_gravcomp.numpy()[0]
        passive = (m.jnt_actgravcomp[m.dof_jntid] == 0) & (gravcomp != 0)
        qfrc = qfrc.copy()
        qfrc[passive] += gravcomp[passive]
    result.update(available=True, source='mujoco' if rigid.use_mujoco_cpu else 'mujoco_warp',
                  sample='last physics substep (before its integration)', substep_s=1. / (execution.config.control_hz * execution.config.substeps))
    dof_map = rigid.mjc_dof_to_newton_dof.numpy()[0]
    newton_to_mj = {int(n): i for i, n in enumerate(dof_map) if int(n) >= 0}
    jtype = model.joint_type.numpy(); q_start = model.joint_q_start.numpy(); qd_start = model.joint_qd_start.numpy()
    lower = model.joint_limit_lower.numpy(); upper = model.joint_limit_upper.numpy()
    joint_q = state.joint_q.numpy(); joint_qd = state.joint_qd.numpy()
    prismatic = int(newton.JointType.PRISMATIC)
    joint_of_dof = {int(qd_start[j]): j for j in range(model.joint_count)}
    jnt_map = rigid.mjc_jnt_to_newton_jnt.numpy()[0]
    source = rigid.mjc_actuator_ctrl_source.numpy(); target = rigid.mjc_actuator_to_newton_idx.numpy()
    by_ctrl = {int(target[a]): a for a in range(m.nu) if int(source[a]) == 1}
    robots = {}
    for binding in execution.model_bindings:
        joints, names = {}, {}
        for name, dof in binding.dofs.items():
            j, mj = joint_of_dof.get(int(dof)), newton_to_mj.get(int(dof))
            if j is None or mj is None:
                continue
            names[j] = name
            low, high = float(lower[int(dof)]), float(upper[int(dof)])
            joints[name] = dict(q=round(float(joint_q[int(q_start[j])]), 5), qd=round(float(joint_qd[int(dof)]), 4),
                                tau=round(float(qfrc[mj]), 4), unit='N' if int(jtype[j]) == prismatic else 'N*m',
                                limits=[None if abs(low) >= 1e9 else round(low, 5), None if abs(high) >= 1e9 else round(high, 5)])
        actuators = {}
        for name, index in binding.actuators.items():
            a = by_ctrl.get(int(index))
            if a is None:
                continue
            f, c, x = float(force[a]), float(ctrl[a]), float(length[a])
            row = dict(ctrl=round(c, 5), force=round(f, 4), length=round(x, 5),
                       joints=[names.get(j) for j in _transmission_joints(mujoco, m, a, jnt_map) if j in names])
            if m.actuator_forcelimited[a]:
                lo, hi = (float(v) for v in m.actuator_forcerange[a])
                row.update(forcerange=[lo, hi], force_saturated=f <= lo + 1e-4 * max(1., abs(lo)) or f >= hi - 1e-4 * max(1., abs(hi)))
            if m.actuator_ctrllimited[a]:
                lo, hi = (float(v) for v in m.actuator_ctrlrange[a])
                row.update(ctrlrange=[lo, hi], ctrl_at_limit=c <= lo or c >= hi)
            # Position servo (force = g*ctrl + b0 + b1*length + b2*velocity, b1 < 0): its length setpoint.
            law = position_law(m.actuator_gaintype[a], m.actuator_biastype[a], m.actuator_gainprm[a], m.actuator_biasprm[a], m.actuator_ctrlspec[a])
            if law is not None:
                setpoint = (law[0] * c + law[1]) / -law[2]
                row.update(setpoint=round(setpoint, 5), error=round(setpoint - x, 5))
            actuators[name] = row
        robots[binding.instance] = dict(joints=joints, actuators=actuators)
    result['robots'] = robots
    return result


def _transmission_joints(mujoco, m, a, jnt_map):
    """Newton joint indices moved by actuator `a` (joint transmission or a fixed tendon over joints)."""
    kind, target = int(m.actuator_trntype[a]), int(m.actuator_trnid[a][0])
    if kind in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
        found = [target]
    elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
        adr, num = int(m.tendon_adr[target]), int(m.tendon_num[target])
        found = [int(m.wrap_objid[k]) for k in range(adr, adr + num) if int(m.wrap_type[k]) == int(mujoco.mjtWrap.mjWRAP_JOINT)]
    else:
        return []
    return [int(jnt_map[j]) for j in found if 0 <= j < len(jnt_map)]
