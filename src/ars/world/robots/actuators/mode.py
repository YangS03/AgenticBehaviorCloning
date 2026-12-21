"""Compile a control mode of the pack's controller.json into its model (base.contracts.robots.controller.chosen_mode).

Each joint of the mode keeps its one MuJoCo actuator; only the law of that actuator changes. A mode without an integral part
stays an affine position servo with other gains, a mode with one becomes a MuJoCo `<pid>` with a bounded integral
(ars.world.robots.actuators.pid). The actuator input keeps its meaning and range, so targets, recordings and policies work
in every mode. Gains are given at the joint; an actuator with gear g gets them divided by g squared.
"""
import numpy as np


def driven(mj_model):
    """{joint name: actuator id} of the joints an actuator drives directly, in model order."""
    import mujoco
    kinds = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    rows = {int(mj_model.actuator_trnid[a, 0]): a for a in range(mj_model.nu) if int(mj_model.actuator_trntype[a]) in kinds}
    return {mj_model.joint(j).name: a for j, a in sorted(rows.items())}


def _node(authored, kinds, name):
    found = [e for e in authored.iter() if e.tag in kinds and e.get('name') == name]
    if len(found) != 1:
        raise ValueError(f'controller_mode: {kinds[0]} {name!r} must be written once in the entry XML')
    return found[0]


def apply(spec, authored, choice, record):
    """Put mode `choice` of the controller record into the MjSpec and its authored XML. Returns (the resolved mode as
    chosen_mode gives it, or None for the default mode; the names of the changed actuators, whose XML the caller writes)."""
    import mujoco
    from ars.base.contracts.robots.actuation import position_law
    from ars.base.contracts.robots.controller import chosen_mode
    mj_model = spec.compile()
    actuators = driven(mj_model)
    mode = chosen_mode(record, actuators, choice)
    if mode is None:
        return None, set()
    names, weightless, fmt = set(), set(), lambda v: format(float(v), '.17g')
    for joint, row in mode['joints'].items():
        a = actuators[joint]
        if sum(int(mj_model.actuator_trnid[k, 0]) == mj_model.joint(joint).id and int(mj_model.actuator_trntype[k]) == int(mj_model.actuator_trntype[a])
               for k in range(mj_model.nu)) != 1:
            raise ValueError(f'controller_mode {choice!r}: joint {joint!r} has more than one actuator')
        element, gear = spec.actuator(mj_model.actuator(a).name), float(mj_model.actuator_gear[a, 0])
        law = position_law(mj_model.actuator_gaintype[a], mj_model.actuator_biastype[a], mj_model.actuator_gainprm[a], mj_model.actuator_biasprm[a],
                           mj_model.actuator_ctrlspec[a])
        if law is None:
            raise ValueError(f'controller_mode {choice!r}: actuator {element.name!r} of joint {joint!r} takes no position target')
        kp, kd, ki = row['kp'] / gear ** 2, row['kd'] / gear ** 2, row.get('ki', 0.) / gear ** 2
        scale = kp / -law[2]
        element.gainprm, element.biasprm, element.dynprm = np.zeros(10), np.zeros(10), np.r_[1., np.zeros(9)]
        element.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        if ki:
            if abs(law[0] + law[2]) > 1e-5 * -law[2] or law[1]:
                raise ValueError(f'controller_mode {choice!r}: actuator {element.name!r} does not take the joint angle as its input, '
                                 'which an integral part needs')
            if not row.get('integral_limit', 0.) > 0:
                raise ValueError(f'controller_mode {choice!r}: ki of joint {joint!r} needs an integral_limit')
            element.gaintype, element.dyntype, element.ctrlspec = mujoco.mjtGain.mjGAIN_PID, mujoco.mjtDyn.mjDYN_PID, 1
            element.gainprm[0] = ki
            element.biasprm[1:3] = -kp, -kd
            element.dynprm[:2] = row['integral_limit'] / abs(gear) / ki, 0.  # MuJoCo's imax bounds the integral of the error, not its force
        else:
            element.gaintype, element.dyntype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtDyn.mjDYN_NONE
            element.gainprm[0] = law[0] * scale
            element.biasprm[:3] = law[1] * scale, -kp, -kd
        if 'torque' in row:
            limit = row['torque'] / abs(gear)
            element.forcelimited, element.forcerange = True, [-limit, limit]
        if 'viscous_friction' in row:
            spec.joint(joint).damping = [row['viscous_friction'], 0., 0.]
            _node(authored, ('joint',), joint).set('damping', fmt(row['viscous_friction']))
        if row.get('holds_weight'):
            weightless.add(int(mj_model.joint(joint).bodyid[0]))
        names.add(element.name)
    for body in range(1, mj_model.nbody):  # parents come before their children
        if body in weightless or int(mj_model.body_parentid[body]) in weightless:
            weightless.add(body)
            spec.body(mj_model.body(body).name).gravcomp = 1.
            _node(authored, ('body',), mj_model.body(body).name).set('gravcomp', '1')
    return mode, names
