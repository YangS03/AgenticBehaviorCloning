"""MuJoCo 4 PID actuators (MJCF ``<pid>``): which ones ARS runs, their gains, and how they reach Newton.

MuJoCo compiles ``<pid>`` to gaintype ``pid``, biastype affine (biasprm = [0, -kp, -kv]), gainprm[0] = ki and, when
``ki`` or ``slewmax`` is set, dyntype ``pid`` with dynprm = [imax, slewmax] (imax bounds the integral of the error,
so the integral force stays below ki x imax) and one activation state per feature, in
the order [slew (effective position setpoint), integral (of the position error)]. MuJoCo C (CPU) and MuJoCo-Warp
(CUDA) both run it; Newton 1.9's MJCF importer does not (it skips ``<pid>`` and reads dyntype/gaintype ``pid`` as
none/fixed). The importer therefore writes each PID actuator as MuJoCo's canonical ``<general>``; ``add_model`` hands
Newton that element without ``dyntype``, ``gaintype`` and ``input`` (newton_source) and then sets those three in
Newton's ``mujoco:actuator_*`` attributes (apply), from which SolverMuJoCo compiles the actuator unchanged.

Supported: one input, ``pos``, ``vel`` or ``ff``. Refused with ``ars.base.contracts.physics.seam.UnsupportedPhysics``
``pid_input`` at import: the default ``pos vel`` and other combined inputs (ARS and Newton map one control per
actuator). The activation states are reset, checkpointed and reloaded like filter states (ars.world.physics.core.execution.execution.activation_slots):
the slew state starts at the commanded setpoint, the integral at zero.
"""
import re

INPUTS = {1: 'pos', 2: 'vel', 4: 'ff'}


def is_pid(model, a):
    import mujoco
    return int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_PID)


def require_inputs(model):
    """Refuse multi-input PID actuators at import: the IR lists one control per actuator."""
    if any(is_pid(model, a) and INPUTS.get(int(model.actuator_ctrlspec[a])) is None for a in range(model.nactuator)):
        from ars.base.contracts.physics.seam import UnsupportedPhysics
        raise UnsupportedPhysics(['pid_input'])


def parameters(model, a):
    """Gains and activation layout of PID actuator a (actuator coordinates: gear x joint angle)."""
    ki, imax, slewmax = float(model.actuator_gainprm[a][0]), float(model.actuator_dynprm[a][0]), float(model.actuator_dynprm[a][1])
    states = (['slew'] if slewmax > 0 else []) + (['integral'] if ki != 0 else [])
    return dict(input=INPUTS[int(model.actuator_ctrlspec[a])], kp=-float(model.actuator_biasprm[a][1]),
                kv=-float(model.actuator_biasprm[a][2]), ki=ki, imax=imax or None, slewmax=slewmax or None, states=states)


_PID_GENERAL = re.compile(r'<general\b[^>]*\bgaintype="pid"[^>]*>')


def newton_source(xml):
    """The resolved MJCF with Newton-unknown attributes removed from canonical PID actuators (see module docstring)."""
    return _PID_GENERAL.sub(lambda m: re.sub(r'\s(dyntype|gaintype|input)="[^"]*"', '', m.group(0)), xml)


def apply(child, ir):
    """Write dyntype, gaintype and input signature of the IR's PID actuators into Newton's actuator attributes."""
    import mujoco
    attributes = child.custom_attributes
    labels = list(attributes['mujoco:actuator_label'].values)
    codes = {v: k for k, v in INPUTS.items()}
    for row in ir.actuators:
        if 'pid' not in row:
            continue
        index = labels.index(row['name'])
        attributes['mujoco:actuator_dyntype'].values[index] = int(row['dyntype'])
        attributes['mujoco:actuator_gaintype'].values[index] = int(mujoco.mjtGain.mjGAIN_PID)
        attributes['mujoco:actuator_ctrlspec'].values[index] = codes[row['pid']['input']]

