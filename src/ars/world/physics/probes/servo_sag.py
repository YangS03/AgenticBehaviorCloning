"""How far a position servo at rest sits from its target because of the weight and the dry friction it carries, from the
gains it runs with: a servo without an integral part holds a load with its position error, error = load / kp. A soft
impedance arm and a hobby arm without gravity compensation rest visibly off their target although nothing is wrong."""
import numpy as np

from ars.base.contracts.robots.actuation import position_law
from ars.base.sim.solvers import mujoco_solver


def servo_sag(execution, binding, actuators):
    """{actuator: (sag, friction)} at the joint (rad or m), for the actuators that drive one joint directly: the joint rests at
    target - sag, up to friction either way. The load is the weight and the bias forces of the last substep less the gravity
    compensation; loads from contacts are not in it. A servo with an integral part has (0, 0). Empty without a MuJoCo
    solver. Read only, world 0; the caller holds the state (``execution.read_state()``)."""
    import mujoco
    rigid = mujoco_solver(execution.solver)
    if rigid is None:
        return {}
    m, data = rigid.mj_model, rigid.mj_data if rigid.use_mujoco_cpu else rigid.mjw_data
    host = (lambda a: a) if rigid.use_mujoco_cpu else lambda a: a.numpy()[0]
    load = host(data.qfrc_bias) - (host(data.qfrc_gravcomp) if m.ngravcomp else 0.)
    index = {int(target): a for a, (source, target) in enumerate(zip(rigid.mjc_actuator_ctrl_source.numpy(),
                                                                    rigid.mjc_actuator_to_newton_idx.numpy())) if int(source) == 1}
    direct = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    result = {}
    for name in actuators:
        a = index.get(int(binding.actuators[name]))
        if a is None or int(m.actuator_trntype[a]) not in direct:
            continue
        law = position_law(m.actuator_gaintype[a], m.actuator_biastype[a], m.actuator_gainprm[a], m.actuator_biasprm[a],
                           m.actuator_ctrlspec[a])
        if law is None:
            continue
        dof = int(m.jnt_dofadr[m.actuator_trnid[a, 0]])
        if m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_PID and m.actuator_gainprm[a, 0] > 0:
            result[name] = 0., 0.
        else:
            kp = -law[2] * float(m.actuator_gear[a, 0]) ** 2
            result[name] = float(load[dof]) / kp, float(m.dof_frictionloss[dof]) / kp
    return result
