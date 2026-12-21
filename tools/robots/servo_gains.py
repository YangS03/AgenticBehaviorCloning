#!/usr/bin/env python3
"""Gains for a position mode whose real gains nobody publishes, from the delay that is known.

A stiff position servo lags behind a moving target by T = (kd + joint damping) / kp, and that lag can be measured from
outside. With the largest joint inertia M of the pack model over its range of motion and a damping ratio z:
omega = 2 z / T, kp = M omega^2, kd = T kp - damping, and an integral part that removes what is left in about
kp / ki seconds. The results are estimates (level `estimated`), written into a mode of controller.json with a range:

    python tools/robots/servo_gains.py content/robots/arms/ur10e/manifest.json --delay 0.05 --ratio 1 1 1 2 2 2

For an impedance mode whose stiffness is known and whose damping is not, --kp gives the speed gain of that damping ratio at
the median inertia:

    python tools/robots/servo_gains.py content/robots/arms/franka-panda/manifest.json --kp 3000 3000 3000 2500 2500 2000 2000
"""
import argparse
import json
from pathlib import Path

import numpy as np


def joint_inertia(model, joints, samples=500, over=np.max):
    """Diagonal of the joint inertia matrix at `joints` over random poses inside the joint ranges: the largest, or `over`."""
    import mujoco
    data, rng, full = mujoco.MjData(model), np.random.default_rng(0), np.zeros((model.nv, model.nv))
    ids = [model.joint(j).id for j in joints]
    limits = [model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi) for j in ids]
    rows = []
    for _ in range(samples):
        for j, (low, high) in zip(ids, limits):
            data.qpos[model.jnt_qposadr[j]] = rng.uniform(low, high)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_crb(model, data)
        mujoco.mj_fullM(model, data, full)
        rows.append([full[model.jnt_dofadr[j], model.jnt_dofadr[j]] for j in ids])
    return over(rows, axis=0)


def impedance_damping(model, joints, kp, ratio=1.):
    """{joint: kd} (three digits) of an impedance with this stiffness and damping ratio at the median joint inertia."""
    kd = 2 * ratio * np.sqrt(np.asarray(kp, float) * joint_inertia(model, joints, over=np.median))
    return {j: float(f'{x:.3g}') for j, x in zip(joints, kd)}


def gains(model, joints, delay, ratio=1., integral_time=.5):
    """{kp, kd, ki: {joint: value}} (three digits) of the servo with this delay."""
    inertia = joint_inertia(model, joints)
    damping = np.array([float(np.ravel(model.dof_damping[model.joint(j).dofadr[0]])[0]) for j in joints])
    kp = inertia * (2 * np.asarray(ratio, float) / delay) ** 2
    values = dict(kp=kp, kd=np.maximum(delay * kp - damping, 0.), ki=kp / integral_time)
    return {f: {j: float(f'{x:.3g}') for j, x in zip(joints, v)} for f, v in values.items()}


def main():
    from ars.world.robots.actuators.mode import driven
    from ars.world.robots.parts.checks import _model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--delay', type=float, help='tracking delay T in seconds')
    parser.add_argument('--kp', type=float, nargs='+', help='known stiffness, one value per joint; gives kd only')
    parser.add_argument('--ratio', type=float, nargs='+', default=[1.], help='damping ratio, one or one per joint')
    parser.add_argument('--integral-time', type=float, default=.5, help='kp / ki in seconds')
    parser.add_argument('--joints', nargs='+', help='joint names; default: every joint an actuator drives directly')
    args = parser.parse_args()
    if (args.delay is None) == (args.kp is None):
        parser.error('give --delay or --kp')
    model, _ = _model(args.manifest, None)
    joints = args.joints or list(driven(model))
    ratio = args.ratio * len(joints) if len(args.ratio) == 1 else args.ratio
    if args.kp is not None:
        print(json.dumps(dict(kd=impedance_damping(model, joints, args.kp, args.ratio[0])), indent=1))
        return
    print(json.dumps(gains(model, joints, args.delay, ratio, args.integral_time), indent=1))


if __name__ == '__main__':
    main()
