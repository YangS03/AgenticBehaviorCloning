"""L4 of the control stack: the robot's real high-frequency joint controller, per device.

The PD law is the pack's own MuJoCo actuator (a position actuator is the MIT-mode law tau = kp (q_des - q) - kd dq of
a Damiao drive; a gripper's internal force limit is its actuator force range). This module adds only what the real
controller adds on top that the actuator cannot express: the gravity feed-forward with the real controller's per-joint
factors (the pack's controller.json gravity_factor, imported as binding.source['gravity_factors']; YAM: the i2rt
SDK yam_v1.yml values). The model's body gravity compensation (gravcomp = 1) supplies g(q); this adds
(factor - 1) x g(q) per joint as a joint force before every substep (from the previous substep's qfrc_gravcomp), so the
joint receives factor x g(q) in total, as on the robot. Not modelled: the drive clipping PD + feed-forward together at
its peak torque (the extra (factor - 1) g(q) is outside the actuator force range).
"""
import numpy as np
import warp as wp


@wp.kernel
def _gravity_feedforward(gravcomp: wp.array(dtype=float), mj_dof: wp.array(dtype=wp.int32),
                         dof: wp.array(dtype=wp.int32), gain: wp.array(dtype=float), count: int, mj_width: int,
                         width: int, last: wp.array(dtype=float), joint_f: wp.array(dtype=float)):
    i = wp.tid()
    w = i // count
    k = i % count
    value = gain[k] * gravcomp[w * mj_width + mj_dof[k]]
    entry = w * width + dof[k]
    joint_f[entry] = joint_f[entry] + value - last[i]
    last[i] = value


class GravityFeedForward:
    """(factor - 1) x qfrc_gravcomp on the listed DOFs of every world, added to control.joint_f before each substep.
    ``last`` holds its own contribution, so other joint-force writers stay additive (forget() after they overwrite)."""

    def __init__(self, execution, dofs, mj_dofs, factors):
        self.execution = execution
        solver = getattr(execution.solver, 'rigid', execution.solver)
        self.cpu = bool(getattr(solver, 'use_mujoco_cpu', False))
        self.solver = solver
        device = execution.model.device
        self.count = len(dofs)
        if self.cpu:
            self.worlds, self.mj_width = 1, int(solver.mj_model.nv)
        else:
            self.worlds, self.mj_width = solver.mjw_data.qfrc_gravcomp.shape
        self.width = execution.model.joint_dof_count // self.worlds
        self.dofs, self.mj_dofs = np.asarray(dofs, np.int64), np.asarray(mj_dofs, np.int64)
        self.gain_values = np.asarray(factors, np.float32) - 1.
        self._mj = wp.array(self.mj_dofs.astype(np.int32), dtype=wp.int32, device=device)
        self._dof = wp.array(self.dofs.astype(np.int32), dtype=wp.int32, device=device)
        self._gain = wp.array(self.gain_values, dtype=float, device=device)
        self.last = wp.zeros(self.worlds * self.count, dtype=float, device=device)

    def before_substep(self, state=None, dt=None):
        joint_f = self.execution.control.joint_f
        if self.cpu:  # MuJoCo C, one world: host arrays (warp CPU arrays share memory with .numpy())
            value = self.gain_values * self.solver.mj_data.qfrc_gravcomp[self.mj_dofs]
            forces, last = joint_f.numpy(), self.last.numpy()
            forces[self.dofs] += value - last
            last[:] = value
            return
        wp.launch(_gravity_feedforward, dim=self.worlds * self.count, device=self.execution.model.device,
                  inputs=[self.solver.mjw_data.qfrc_gravcomp.flatten(), self._mj, self._dof, self._gain, self.count,
                          self.mj_width, self.width, self.last, joint_f])

    def forget(self, mask=None):
        """joint_f was overwritten (set_joint_forces, a reset) in the masked worlds (all when None)."""
        if mask is None:
            self.last.zero_()
            return
        last = wp.to_torch(self.last).view(self.worlds, self.count)
        if isinstance(mask, wp.array):
            mask = wp.to_torch(mask)
        last.masked_fill_(mask[:self.worlds].view(-1, 1).to(last.device), 0.)


def gravity_feedforward(execution, instance, binding):
    """The gravity feed-forward of ``instance`` when its pack's controller declares factors other than 1, else None
    (the control stack effect runs it before every substep and forgets it on resets)."""
    factors = binding.source.get('gravity_factors') or {}
    joints = [j for j, f in factors.items() if j in binding.dofs and f != 1.]
    if not joints:
        return None
    if execution.config.solver != 'mujoco':
        raise ValueError(f'control stack: {instance!r} gravity feed-forward needs the MuJoCo solver')
    solver = getattr(execution.solver, 'rigid', execution.solver)
    to_newton = np.asarray(solver.mjc_dof_to_newton_dof.numpy()).reshape(-1)
    nv = len(to_newton) if getattr(solver, 'use_mujoco_cpu', False) else solver.mjw_data.qfrc_gravcomp.shape[1]
    to_newton = to_newton[:nv]
    dofs = [binding.dofs[j] for j in joints]
    mj = [int(np.flatnonzero(to_newton == d)[0]) for d in dofs]
    return GravityFeedForward(execution, dofs, mj, [float(factors[j]) for j in joints])


def actuator_law(mj, a):
    """(g0, b0, b1, [(MuJoCo joint id, coefficient)]) of MuJoCo actuator ``a`` when its force is the affine position
    law g0 u + b0 + b1 length, with length = sum coefficient x qpos[joint] through a joint or a fixed tendon of joints
    (an arm's position servo, a tendon-driven gripper alike); None otherwise (motor laws, spatial tendons). Shared by
    the Execution path (actuator_equilibrium) and raw MuJoCo/MJWarp scenes (control.raw)."""
    import mujoco
    from ars.base.contracts.robots.actuation import position_law
    law = position_law(mj.actuator_gaintype[a], mj.actuator_biastype[a], mj.actuator_gainprm[a], mj.actuator_biasprm[a], mj.actuator_ctrlspec[a])
    if law is None:
        return None
    gear, kind, target = float(mj.actuator_gear[a, 0]), int(mj.actuator_trntype[a]), int(mj.actuator_trnid[a, 0])
    if kind == int(mujoco.mjtTrn.mjTRN_JOINT):
        terms = [(target, gear)]
    elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
        start, num = int(mj.tendon_adr[target]), int(mj.tendon_num[target])
        wraps = range(start, start + num)
        if not num or any(int(mj.wrap_type[w]) != int(mujoco.mjtWrap.mjWRAP_JOINT) for w in wraps):
            return None
        terms = [(int(mj.wrap_objid[w]), gear * float(mj.wrap_prm[w])) for w in wraps]
    else:
        return None
    return *law, terms


def actuator_equilibrium(execution, ctrl_indices):
    """How each listed actuator input (world-0 index into control.mujoco.ctrl) holds the robot still where it is: the
    input at which its own actuator law (MuJoCo affine gain/bias: force = g0 u + b0 + b1 length) gives zero force at
    rest, written as u = offset + sum_k coef_k q[coord_k] over Newton joint coordinates. Works through joint and fixed
    tendon transmissions (an arm's position servo, a tendon-driven gripper alike). Returns (coords (C, K) int64,
    coefs (C, K) float32, offset (C,) float32, mapped (C,) bool); unmapped inputs (motor laws, non-fixed tendons) keep
    their current value on a set-state."""
    import mujoco
    model = execution.model
    solver = getattr(execution.solver, 'rigid', execution.solver)
    count = len(ctrl_indices)
    mj = getattr(solver, 'mj_model', None)
    if mj is None or getattr(solver, 'mjc_actuator_to_newton_idx', None) is None:
        return np.zeros((count, 1), np.int64), np.zeros((count, 1), np.float32), np.zeros(count, np.float32), \
            np.zeros(count, bool)
    source = solver.mjc_actuator_ctrl_source.numpy()
    to_newton = solver.mjc_actuator_to_newton_idx.numpy()
    by_ctrl = {int(n): a for a, (s, n) in enumerate(zip(source, to_newton)) if s == 1}
    dof_map = np.asarray(solver.mjc_dof_to_newton_dof.numpy()).reshape(-1)
    qd_start, q_start = model.joint_qd_start.numpy(), model.joint_q_start.numpy()
    coord_of_dof = {int(qd_start[j]): int(q_start[j]) for j in range(model.joint_count)}
    mujoco_attrs = getattr(model, 'mujoco', None)
    dof_ref = getattr(mujoco_attrs, 'dof_ref', None)
    dof_ref = dof_ref.numpy() if dof_ref is not None else None
    scalar = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}

    def joint_terms(joint, coef):  # (coordinate, coefficient, constant) of qpos[joint] * coef, or None
        if int(mj.jnt_type[joint]) not in scalar:
            return None
        dof = int(dof_map[int(mj.jnt_dofadr[joint])])
        coord = coord_of_dof.get(dof)
        if coord is None:
            return None
        ref = float(dof_ref[dof]) if dof_ref is not None else 0.
        return coord, coef, coef * ref  # MuJoCo qpos = Newton q + dof_ref

    rows = []
    for index in ctrl_indices:
        a = by_ctrl.get(int(index))
        law = actuator_law(mj, a) if a is not None else None
        terms = None if law is None else [joint_terms(joint, coef) for joint, coef in law[3]]
        if terms is None or any(t is None for t in terms):
            rows.append(None)
            continue
        g0, b0, b1 = law[:3]
        # 0 = g0 u + b0 + b1 (sum coef (q + ref))  ->  u = -(b0 + b1 sum coef ref) / g0 - (b1 / g0) sum coef q
        rows.append(([t[0] for t in terms], [-b1 * t[1] / g0 for t in terms],
                     -(b0 + b1 * sum(t[2] for t in terms)) / g0))
    width = max([len(r[0]) for r in rows if r is not None], default=1)
    coords, coefs = np.zeros((count, width), np.int64), np.zeros((count, width), np.float32)
    offset, mapped = np.zeros(count, np.float32), np.zeros(count, bool)
    for c, row in enumerate(rows):
        if row is None:
            continue
        coords[c, :len(row[0])], coefs[c, :len(row[1])], offset[c], mapped[c] = row[0], row[1], row[2], True
    return coords, coefs, offset, mapped
