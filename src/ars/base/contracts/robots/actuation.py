"""The position law of a MuJoCo actuator, whichever MJCF element it was written with."""
import math

# mjtGain, mjtBias and mjtDyn numbers; Newton stores the same ones in its mujoco:actuator_* arrays.
_GAIN_FIXED, _GAIN_PID, _BIAS_AFFINE, _DYN_NONE, _DYN_PID, _INPUT_POSITION = 0, 5, 1, 0, 6, 1


def position_law(gaintype, biastype, gainprm, biasprm, ctrlspec=_INPUT_POSITION):
    """(g0, b0, b1) of an actuator that pulls its length towards its input, force = g0 u + b0 + b1 length + (speed and
    integral parts), b1 < 0; None for every other actuator. A `<position>` servo and a `<pid>` with position input are
    both one: a PID holds its gain in the bias and its integral gain in gainprm."""
    if int(biastype) != _BIAS_AFFINE or not float(biasprm[1]) < 0:
        return None
    b0, b1 = float(biasprm[0]), float(biasprm[1])
    if int(gaintype) == _GAIN_PID:
        return (-b1, b0, b1) if int(ctrlspec) == _INPUT_POSITION else None
    return (float(gainprm[0]), b0, b1) if int(gaintype) == _GAIN_FIXED and float(gainprm[0]) != 0 else None


def joint_servo(dyntype, gear, law):
    """True when the actuator with this `position_law` takes the angle of its joint as its input: unit gain and gear, no
    filter between the input and the servo."""
    return (law is not None and int(dyntype) in (_DYN_NONE, _DYN_PID) and float(gear[0]) == 1 and all(float(v) == 0 for v in gear[1:])
            and law[0] > 0 and abs(law[0] + law[2]) < 1e-5 and math.isfinite(law[1]))
