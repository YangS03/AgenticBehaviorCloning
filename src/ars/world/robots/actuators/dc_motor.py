"""MuJoCo 4 DC motor actuators (MJCF ``<dcmotor>``): which ones ARS runs, and their rating from the compiled model.

Newton's SolverMuJoCo passes ``<dcmotor>`` to MuJoCo C (CPU) and MuJoCo-Warp (CUDA) unchanged, with one control
per actuator row. Supported: a single ``pos``, ``vel`` or ``voltage`` input and algebraic current (no actuator
state). Refused with ``ars.base.contracts.physics.seam.UnsupportedPhysics``:
- ``dc_motor_input`` (raised by the importer): ``ff``, ``none`` or combined inputs. ARS and Newton map one control
  per actuator (Newton raises too); combined inputs also make MuJoCo's ``nu`` (controls) differ from ``nactuator``.
- ``stateful_dc_motor`` (capability row, raised by ``require_dynamics``): ``inductance``, ``thermal``, ``lugre``, a controller integral term (``ki``) or ``slewmax``
  each add an activation state, which ARS resets, checkpoints and reloads only for filter actuators.

Compiled parameter layout (MuJoCo 4.1, also read by MuJoCo-Warp ``util_misc.dcmotor_*``): gainprm = [R, K, ..,
kp, ki, kd, Vmax]; the saturation torque is forcerange; position/velocity inputs are in actuator coordinates
(gear x joint angle or speed).
"""
INPUTS = {1: 'pos', 2: 'vel', 8: 'voltage'}
_VOLTAGE = 8


def is_dc_motor(model, a):
    import mujoco
    return int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_DCMOTOR)


def input_name(model, a):
    """The control input; 0 is MuJoCo's automatic signature, voltage for a DC motor."""
    return INPUTS.get(int(model.actuator_ctrlspec[a]) or _VOLTAGE)


def require_inputs(model):
    """Refuse at import: ARS and Newton read one control per actuator, so the IR cannot even list these actuators."""
    if model.nu != model.nactuator or any(input_name(model, a) is None for a in range(model.nactuator) if is_dc_motor(model, a)):
        from ars.base.contracts.physics.seam import UnsupportedPhysics
        raise UnsupportedPhysics(['dc_motor_input' if any(is_dc_motor(model, a) for a in range(model.nactuator))
                                  else 'multi_input_actuator'])


def unsupported_features(model, motors):
    return ['stateful_dc_motor'] if any(int(model.actuator_actnum[a]) for a in motors) else []


def rating(model, a):
    """Electrical constants and the torque-speed limits they imply, motor side and at the joint (through gear[0]).

    The supply voltage is the controller's Vmax for pos/vel inputs and the larger |ctrlrange| bound for the voltage
    input; without one the stall torque is unbounded unless a saturation torque is set. Joint values are N m (N for
    slide joints) and rad/s (m/s)."""
    gain = model.actuator_gainprm[a]
    resistance, constant = float(gain[0]), float(gain[1])
    kind = input_name(model, a)
    if kind == 'voltage':
        supply = float(abs(model.actuator_ctrlrange[a]).max()) if model.actuator_ctrllimited[a] else None
    else:
        supply = float(gain[7]) if gain[7] > 0 else None
    saturation = float(abs(model.actuator_forcerange[a]).max()) if model.actuator_forcelimited[a] else None
    stall = None if supply is None else constant * supply / resistance
    if saturation is not None:
        stall = saturation if stall is None else min(stall, saturation)
    gear = abs(float(model.actuator_gear[a][0]))
    return dict(input=kind, resistance_ohm=resistance, motor_constant_Nm_per_A=constant, gear=gear,
                supply_voltage_V=supply, saturation_torque_Nm=saturation, stall_torque_Nm=stall,
                joint_torque_limit=None if stall is None else stall * gear,
                joint_no_load_speed=None if supply is None or constant <= 0 or gear == 0 else supply / constant / gear)
