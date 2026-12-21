"""The ARS control stack (world.physics.control) on the raw MuJoCo / MuJoCo-Warp cable-tie scene.

tcp target (expert) -> IK (ik.py) -> joint_target -> JointSetpoints (interpolation + speed / acceleration limit) ->
the robot's own joint controller (the pack's MuJoCo position actuators, plus the real controller's gravity
feed-forward). Every actuator of both arms is a channel of ONE JointSetpoints per model, arm joints and grippers
alike: 14 channels, in the order of channels(info) (left joint1..6, left gripper, right joint1..6, right gripper).

Limits follow world.physics.control.stack.channel_limits: speed = the pack's datasheet speed (part.json
actuator_limits) x |d input / d joint| of the actuator's own law x speed_fraction (CT_SPEED_FRACTION, default the
contract's RL_SPEED_FRACTION), acceleration = speed / ACCEL_RAMP_S; input range = the actuator ctrlrange.
The expert streams one waypoint per update (CTRL_EVERY substeps): set(targets, steps=CTRL_EVERY) projects it to the
range and to speed x CTRL_EVERY substeps from the ramp, exactly as an RL policy step is projected; the projected
waypoint (goal) is the joint_target that recordings store.

Gravity feed-forward (world.physics.control.joint_controller): the pack's controller.json gravity_factor f per
joint; the model's body gravcomp supplies g(q), this adds (f - 1) x qfrc_gravcomp of the previous substep as
qfrc_applied before every substep (CT_GRAV_FF=0 turns it off).
"""
import json
import os

import mujoco
import numpy as np
import warp as wp

from ars.base.contracts.robots.control import ACCEL_RAMP_S, RL_SPEED_FRACTION, speed_fraction as checked_fraction
from ars.world.physics.control.setpoints import JointSetpoints

import scene as S

SPEED_FRACTION = float(os.environ.get('CT_SPEED_FRACTION', '0')) or RL_SPEED_FRACTION
GRAV_FF = int(os.environ.get('CT_GRAV_FF', '1'))


def channels(info):
    """Actuator ids of the stack channels: both arms, joints then gripper."""
    return [int(a) for arm in S.ARMS for a in list(info[f'{arm}_act']) + [info[f'{arm}_grip_act']]]


def arm_slice(arm):
    k = S.ARMS.index(arm)
    return slice(7 * k, 7 * k + 7)


ARM_PACK = 'content/robots/arms/yam-v1-linear-4310'


def _packs():
    """instance -> robot pack directory."""
    return {arm: S.REPO / ARM_PACK for arm in S.ARMS}


def _si(value, unit):
    return float(value) * (1e-3 if unit.startswith('mm') else 1.)


def limits(m, acts, fraction=SPEED_FRACTION):
    """(names, speed, accel, lower, upper) per channel, the stack's rule (stack.channel_limits) on a raw MjModel."""
    fraction = checked_fraction(fraction)
    packs = _packs()
    names, speed = [], []
    for a in acts:
        name = m.actuator(a).name
        instance, local = name.split('__', 1)
        row = json.loads((packs[instance] / 'part.json').read_text())['actuator_limits'][local]
        if 'tendon' in row or m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f'{name}: only joint transmissions are mapped here')
        joint = m.actuator_trnid[a, 0]
        if m.joint(joint).name != f'{instance}__{row["joint"]}':
            raise ValueError(f'{name}: pack row joint {row["joint"]} is not the actuated joint {m.joint(joint).name}')
        g0, b1, gear = m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_gear[a, 0]
        slope = abs(b1 / g0 * gear) if g0 else 0.
        if not slope > 0:
            raise ValueError(f'{name}: not a position law; its speed cannot be limited')
        names.append(name)
        speed.append(fraction * _si(row['max_speed']['value'], row['speed_unit']) * slope)
    speed = np.asarray(speed, np.float32)
    rng = m.actuator_ctrlrange[acts]
    return names, speed, speed / ACCEL_RAMP_S, rng[:, 0].astype(np.float32), rng[:, 1].astype(np.float32)


def gravity_factors(m):
    """(dof ids, f - 1) of the joints whose real controller feeds f x g(q) forward with f != 1."""
    from ars.world.robots.manager import gravity_factors as pack_factors
    packs = _packs()
    dofs, gains = [], []
    for instance, pack in packs.items():
        for joint, f in pack_factors(pack / 'manifest.json').items():
            if f != 1.0:
                dofs.append(int(m.jnt_dofadr[m.joint(f'{instance}__{joint}').id]))
                gains.append(f - 1.0)
    return np.asarray(dofs, np.int32), np.asarray(gains, np.float32)


@wp.kernel
def _gravity_ff(gravcomp: wp.array2d(dtype=float), dof: wp.array(dtype=wp.int32), gain: wp.array(dtype=float),
                applied: wp.array2d(dtype=float)):
    w, k = wp.tid()
    applied[w, dof[k]] = gain[k] * gravcomp[w, dof[k]]


class Stack:
    """JointSetpoints of the 14 robot channels in ``worlds`` worlds of one model, on a flat float32 ctrl array
    (MuJoCo-Warp: mjw_data.ctrl flattened; CPU: a float32 copy that substep() writes into MjData.ctrl)."""

    def __init__(self, m, info, ctrl, worlds, dt, substeps, device=None, fraction=SPEED_FRACTION):
        self.acts = channels(info)
        self.fraction = checked_fraction(fraction)
        self.names, self.speed, self.accel, self.lower, self.upper = limits(m, self.acts, self.fraction)
        index = np.asarray([[w * m.nu + a for a in self.acts] for w in range(worlds)], np.int32)
        self.sp = JointSetpoints(ctrl, index, self.speed, self.accel, self.lower, self.upper, dt, names=self.names)
        self.substeps, self.worlds, self.dt = int(substeps), worlds, float(dt)
        self.grav_dofs, self.grav_gain = gravity_factors(m) if GRAV_FF else (np.zeros(0, np.int32), np.zeros(0, np.float32))
        device = ctrl.device
        self._dof = wp.array(self.grav_dofs, dtype=wp.int32, device=device)
        self._gain = wp.array(self.grav_gain, dtype=float, device=device)

    def describe(self):
        return dict(stack='world.physics.control.setpoints.JointSetpoints', channels=self.names,
                    speed=[float(v) for v in self.speed], accel=[float(v) for v in self.accel],
                    lower=[float(v) for v in self.lower], upper=[float(v) for v in self.upper],
                    speed_fraction=self.fraction, accel_ramp_s=ACCEL_RAMP_S,
                    waypoint_substeps=self.substeps, substep_dt=self.dt,
                    gravity_feedforward=dict(zip([int(d) for d in self.grav_dofs], [float(g) + 1 for g in self.grav_gain])))

    def command(self, targets):
        """One waypoint per world (worlds, 14): a wp.array on the stack's device (graph-capturable) or host values."""
        self.sp.set(targets, steps=self.substeps)

    def before_substep_gpu(self, dd):
        self.sp.before_substep()
        if len(self.grav_dofs):
            wp.launch(_gravity_ff, dim=(self.worlds, len(self.grav_dofs)), inputs=[dd.qfrc_gravcomp, self._dof, self._gain],
                      outputs=[dd.qfrc_applied], device=self.sp.device)

    def before_substep_cpu(self, d):
        self.sp.before_substep()
        d.ctrl[self.acts] = self.sp.ctrl.numpy()[self.acts]
        if len(self.grav_dofs):
            d.qfrc_applied[self.grav_dofs] = self.grav_gain * d.qfrc_gravcomp[self.grav_dofs]

    def state_rows(self):
        """(worlds, 6, 14) float32 interpolation state: start, goal, step, steps, q, v (JointSetpoints.state())."""
        st = self.sp.state()
        return np.stack([st[k].reshape(self.worlds, -1).astype(np.float32) for k in STATE_KEYS], 1)

    def restore_rows(self, rows):
        rows = np.asarray(rows)
        self.sp.restore({k: (rows[:, i].astype(np.int32) if k in ('step', 'steps') else rows[:, i].astype(np.float32)).reshape(-1)
                         for i, k in enumerate(STATE_KEYS)})


STATE_KEYS = ('start', 'goal', 'step', 'steps', 'q', 'v')
GOAL, SETPOINT = STATE_KEYS.index('goal'), STATE_KEYS.index('q')
