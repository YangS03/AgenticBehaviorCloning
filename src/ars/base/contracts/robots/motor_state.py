"""What a robot's motors report while the motor model runs: joint current, temperature, protection state and faults.

The interface between the simulated motors (world.physics.effects.mujoco.motors, reached through the ControlStack) and everything that
reads or commands them (agent tools, watchers, policies). Pure data: no engine and no device names. The numbers of a
device (limits, temperatures, codes) are in its pack's controller.json; `MotorSpec` carries the part a reader needs.

Switch: the scene's robot entry, `model_robots[i].motor_model` (`switch`):

    "motor_model": {}                              on, everything from the pack
    "motor_model": {"start_temperature_c": 70}     start every motor of the robot at 70 degrees Celsius
    "motor_model": {"ambient_c": 30}               another room temperature

Absent (the default) nothing is computed and no field below exists. A robot whose pack has no motor data rejects it. A
robot has one kind of simulated device (several equal ones are fine), so one MotorSpec describes it.

ControlStack methods (world.physics.control.stack); all return None / raise ValueError for a robot without the model:

    motor_spec(instance) -> MotorSpec                                     constant during a run
    motor_state(instance, world_id=0) -> {field: list}                    one value per joint, in MotorSpec.joints order
    motor_arrays(instance) -> {field: device array [worlds, joints]}      for policies; no host copy
    enable_motors(instance, joints=None, world_id=0) -> {joint: reason}   the device's enable request; reason '' = enabled

`motor_state` describes the end of the last physics substep and costs one device read. Order and sign: `joints` are the
prepared model's joint names (composed robots carry the part prefix); current is positive when the motor pushes the
joint in its positive direction.

Life of a fault: error_code != 0 and enabled False -> the motor gives no torque, other joints go on -> the device clears
the code by its own rule (cool enough, or a time) -> error_code 0, still enabled False and still no torque ->
enable_motors -> enabled True, and the motor moves to its present target at once (targets are accepted while it is
disabled). A request while the code is present changes nothing and returns the reason. A fatal code
never clears; only a reset of the world does. A warning or information code leaves enabled True.

A world reset restores the start temperature, no code and every motor enabled. Checkpoints and undo keep all fields.
"""
from dataclasses import dataclass

from ars.base.contracts.validate import number

# Who may see a field. `reported`: the real device sends it, so the agent under test and a policy may see it when the
# pack lists it under reported_signals. `hidden`: true in the simulation and not on the wire of the device: build and
# evaluator tiers only, never the agent under test.
REPORTED = 'reported'
HIDDEN = 'hidden'

# field -> (type, unit, visibility, meaning)
FIELDS = {
    'current_a': (float, 'A', REPORTED, 'motor current that produces torque (q axis), signed'),
    'chip_temperature_c': (float, 'degC', REPORTED, 'temperature the joint driver measures and protects itself by'),
    'current_limit_active': (bool, '', REPORTED, 'the requested torque was cut by the current limit in this substep'),
    'enabled': (bool, '', REPORTED, 'the motor accepts commands; False after a fault until enable_motors'),
    'error_code': (int, '', REPORTED, 'the active device code (MotorSpec.codes), 0 = none; the most severe one'),
    'winding_temperature_c': (float, 'degC', HIDDEN, 'estimated temperature of the copper'),
    'current_limit_a': (float, 'A', HIDDEN, 'largest current allowed now (lower while the driver is hot)'),
    'torque_limit': (float, 'N*m', HIDDEN, 'largest joint torque allowed now (N for a slide joint)'),
    'last_error_code': (int, '', HIDDEN, 'the last code that stopped the motor since the reset, 0 = none'),
    'fault_count': (int, '', HIDDEN, 'how often a code stopped the motor since the reset; watchers compare it'),
}

SEVERITIES = ('info', 'warning', 'stop', 'fatal')  # only stop and fatal remove the torque


@dataclass(frozen=True)
class MotorCode:
    """One code the device really sends (pack protection.codes). Packs whose maker publishes no codes have none: the
    protection still acts, error_code stays 0 for warnings and is UNPUBLISHED for a stop."""
    code: int
    name: str
    severity: str
    text: str          # what it means
    recovery: str      # what the user of the device has to do


UNPUBLISHED = -1  # stopped by the protection; the maker publishes no number


@dataclass(frozen=True)
class MotorSpec:
    """The constant part, from the pack. Lists run over `joints`; None = the maker does not publish it."""
    joints: tuple
    max_current_a: tuple            # firmware current ceiling
    torque_per_ampere: tuple        # N*m of joint torque per ampere
    warning_c: float                # the device warns above this
    warning_clear_c: float
    derating_c: tuple               # (start, end): the allowed current falls linearly between them
    derated_current_a: float        # what is left at the end
    fault_c: float                  # the joint stops above this
    fault_clear_c: float            # and may be enabled again below this
    reported: tuple                 # the REPORTED fields this device sends
    report_hz: float
    codes: tuple                    # MotorCode
    estimated: tuple                # model quantities that are fitted or estimated, not published by the maker


def switch(value):
    """The checked `motor_model` entry of a scene robot."""
    if not isinstance(value, dict) or set(value) - {'start_temperature_c', 'ambient_c'}:
        raise ValueError("motor_model must be an object with only start_temperature_c and ambient_c")
    for name, low, high in (('start_temperature_c', 0., 150.), ('ambient_c', -20., 60.)):
        if name in value and not low <= number(value[name], 'motor_model ' + name) <= high:
            raise ValueError(f'motor_model {name} must be between {low:g} and {high:g} degrees Celsius')
    return {k: float(v) for k, v in value.items()}


# reasons of enable_motors
ENABLE_OK = ''
ENABLE_FAULT_ACTIVE = 'fault_active'    # the code is still present (still too hot, or its time has not passed)
ENABLE_FATAL = 'needs_power_cycle'
