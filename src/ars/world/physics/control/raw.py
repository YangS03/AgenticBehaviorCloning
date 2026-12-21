"""The control stack's pack limits and L4 gravity feed-forward for scenes that run MuJoCo or MJWarp directly (no ARS
Execution), e.g. playgrounds with flex objects. Same rules and kernel as the Execution path (control.stack,
control.joint_controller); only the indexing differs (MuJoCo actuator / joint ids instead of Newton bindings).

- pack_control(manifest_path)                         {'actuator_limits': part.json rows, 'gravity_factors': controller.json}
- channel_limits(mj, actuator_ids, rows, fraction)    (speed, accel) per actuator input, as control.stack.channel_limits
- GravityFeedForward(mj, factors).apply(data)         (factor - 1) x qfrc_gravcomp added to qfrc_applied, MuJoCo or MJWarp
"""
import numpy as np

from ars.world.physics.control.joint_controller import _gravity_feedforward, actuator_law
from ars.world.physics.control.stack import row_input_speed, speed_and_accel


def pack_control(manifest_path):
    """The control data of one robot pack (its manifest path): part.json actuator_limits and controller.json
    gravity_factor per joint, keyed by the pack's own actuator / joint names."""
    from ars.world.robots.manager import actuator_limits, gravity_factors
    return {'actuator_limits': actuator_limits(manifest_path), 'gravity_factors': gravity_factors(manifest_path)}


def _joint_id(mj, name, prefix):
    import mujoco
    full = prefix(name) if callable(prefix) else prefix + name
    joint = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, full)
    if joint < 0:
        raise ValueError(f'control stack: model has no joint {full!r}')
    return joint


def channel_limits(mj, actuator_ids, rows, fraction=None, prefix=''):
    """(speed, accel) lists for the MuJoCo actuators ``actuator_ids`` from their pack rows (``rows[k]`` = the
    part.json actuator_limits row of actuator_ids[k]): the datasheet speed in input units x speed_fraction, accel =
    speed / ACCEL_RAMP_S. A joint row's slope is |d input / d joint| of the actuator's own MuJoCo law; ``prefix`` maps
    the pack's joint names to the model's: a string prepended (a pack attached under a namespace) or a callable."""
    speeds = []
    for a, row in zip(actuator_ids, rows):
        if 'max_speed' not in row or ('tendon' in row and 'stroke' not in row):
            raise ValueError(f'control stack: actuator {a} has no usable max_speed (part.json actuator_limits)')
        law, slope = actuator_law(mj, int(a)), 0.
        if law is not None and 'stroke' not in row and 'tendon' not in row:
            joint = _joint_id(mj, row['joint'], prefix)
            slope = abs(sum(-law[2] * coef / law[0] for j, coef in law[3] if j == joint))
        span = tuple(map(float, mj.actuator_ctrlrange[a])) if mj.actuator_ctrllimited[a] else None
        speeds.append(row_input_speed(row, slope, span, f'actuator {a}'))
    return speed_and_accel(speeds, fraction)


class GravityFeedForward:
    """(factor - 1) x qfrc_gravcomp on the listed joints, added to qfrc_applied before each step (the pack's real
    controller compensates gravity by ``factor``; MuJoCo's body gravcomp already gives factor 1, so the arm's bodies
    must carry gravcomp="1" as the pack MJCF declares it). ``factors`` = {joint name: factor} (pack_control()['gravity_factors']).
    apply() keeps its own last contribution, so other qfrc_applied writers stay additive (forget() after they
    overwrite). Works on mujoco.MjData (one world) and mujoco_warp Data (all worlds)."""

    def __init__(self, mj, factors, prefix=''):
        joints = [(_joint_id(mj, name, prefix), float(f)) for name, f in factors.items() if float(f) != 1.]
        self.dofs = np.asarray([int(mj.jnt_dofadr[j]) for j, _ in joints], np.int64)
        self.gain = np.asarray([f - 1. for _, f in joints], np.float32)
        self.nv, self.last, self._wp = int(mj.nv), None, None

    def apply(self, data):
        if not len(self.dofs):
            return
        if isinstance(data.qfrc_applied, np.ndarray):  # MuJoCo C, one world
            value = self.gain * data.qfrc_gravcomp[self.dofs]
            data.qfrc_applied[self.dofs] += value - (0. if self.last is None else self.last)
            self.last = value
            return
        import warp as wp
        worlds, device = data.qfrc_applied.shape[0], data.qfrc_applied.device
        if self._wp is None:
            dofs = wp.array(self.dofs.astype(np.int32), dtype=wp.int32, device=device)
            self._wp = dofs, wp.array(self.gain, dtype=float, device=device)
            self.last = wp.zeros(worlds * len(self.dofs), dtype=float, device=device)
        dofs, gain = self._wp
        wp.launch(_gravity_feedforward, dim=worlds * len(self.dofs), device=device,
                  inputs=[data.qfrc_gravcomp.flatten(), dofs, dofs, gain, len(self.dofs), self.nv, self.nv, self.last,
                          data.qfrc_applied.flatten()])

    def forget(self):
        """qfrc_applied was overwritten (a reset)."""
        if isinstance(self.last, np.ndarray):
            self.last = None
        elif self.last is not None:
            self.last.zero_()
