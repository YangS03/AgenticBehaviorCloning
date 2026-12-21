"""Joint-space setpoints. Velocity and acceleration are in units per control tick."""
import math

import numpy as np

from ars.base.contracts.robots.tracking import DEVIATION_LIMIT


def limits(hz, binding, actuators, caps=None):
    declared = binding.source.get('actuator_limits', {})
    if caps is None:
        caps = [declared[a]['max_speed']['value']/hz if a in declared else 1/hz for a in actuators]
    speed = np.array([min(cap, declared[a]['max_speed']['value']/hz) if a in declared else cap
                      for cap,a in zip(caps,actuators)])
    # Pack limits specify speed and effort. Use a 50 ms ramp to the selected speed.
    return speed, speed / (.05 * hz)


def duration(delta, velocity, acceleration):
    distance = np.abs(delta)
    # Cubic Hermite with monotone end slopes <= secant: |v| <= 1.5*d/T, |a| <= 6*d/T².
    return max(1, math.ceil(np.max(np.maximum(1.5*distance/velocity, np.sqrt(6*distance/acceleration)))))


def blended(start, targets, bounds, velocity=None):
    points = np.array([start, *targets])
    delta = np.diff(points, axis=0)
    ticks = [duration(d, *limit) for d,limit in zip(delta,bounds)]
    while True:
        if max(ticks) > 10000:raise ValueError('waypoint exceeds motion step limit')
        slopes = delta / np.array(ticks)[:, None]
        tangent = np.zeros_like(points)
        tangent[1:-1] = np.where(slopes[:-1]*slopes[1:] > 0, np.sign(slopes[:-1]) *
                                  np.minimum(abs(slopes[:-1]), abs(slopes[1:])), 0)
        if velocity is None:break
        speed, accel = bounds[0]
        tangent[0] = np.clip(velocity,-speed,speed)
        # A Hermite segment has linear acceleration and quadratic velocity.
        n = ticks[0]
        a0 = (6*slopes[0]-4*tangent[0]-2*tangent[1])/n
        a1 = (-6*slopes[0]+2*tangent[0]+4*tangent[1])/n
        u = np.clip(np.divide(a0,a0-a1,out=np.zeros_like(a0),where=a0!=a1),0,1)
        extremum = tangent[0]+n*u*(a0+.5*u*(a1-a0))
        if (np.maximum(abs(a0),abs(a1))<=accel).all() and (abs(extremum)<=speed+1e-14).all():break
        ticks[0] *= 2
    segments = []
    for i,n in enumerate(ticks):
        u = np.arange(1,n+1)[:,None] / n
        segments.append(points[i] + u*u*(3-2*u)*delta[i] +
                        n*u*(1-u)*((1-u)*tangent[i]-u*tangent[i+1]))
    return segments


def trapezoid(start, target, max_delta, ticks):
    """Fit symmetric ramps in the time left by the fixed tick count and increment caps."""
    transit = float(np.max(np.abs(target-start) / max_delta))
    if transit > ticks + 1e-9:
        raise ValueError('steps insufficient for max_step_delta (rad/m per control step)')
    ramp = max(0, min(ticks//2, math.floor(ticks-transit)))
    t = np.arange(1,ticks+1)
    area = t.astype(float)
    if ramp:
        area = np.where(t < ramp, t*t/(2*ramp),
                        np.where(t > ticks-ramp, ticks-ramp-(ticks-t)**2/(2*ramp), t-ramp/2))
    curve = start + (area/(ticks-ramp))[:,None]*(target-start)
    curve[-1] = target
    return curve


def transit_profile(start, target, velocity, speed, acceleration, horizon):
    """Acceleration-limited ramp, cruise and brake, in joint units per tick."""
    distance = target-start
    # Choose the direction after braking, including when the new target is behind the stopping point.
    direction = math.copysign(1., distance - velocity*abs(velocity)/(2*acceleration))
    v = direction*velocity
    d = direction*distance
    peak = min(speed, math.sqrt(max(0., acceleration*d + .5*v*v)))
    # Subtracting consecutive position samples must also respect the increment cap after rounding.
    if peak == speed:peak = max(0.,peak-2*math.ulp(max(abs(start),abs(target),speed)))
    if horizon and distance:
        # Leave a braking tail after the caller's last tick. Only simulation time consumes it.
        peak = min(peak, max(abs(distance),abs(distance-velocity*abs(velocity)/(2*acceleration)))/(horizon + speed/acceleration))
    if peak == 0:
        return (start, velocity, -math.copysign(acceleration,velocity), abs(v)/acceleration, 0., 0., 0.)
    ramp = abs(peak-v)/acceleration
    cruise = max(0., (d - .5*(v+peak)*ramp - .5*peak**2/acceleration)/peak)
    return (start, velocity, direction*math.copysign(acceleration,peak-v), ramp,
            direction*peak, cruise, peak/acceleration)


def transit_sample(profile, target, tick):
    start, v, a, ramp, peak, cruise, brake = profile
    if tick >= ramp+cruise+brake:return target
    if tick <= ramp:return start + tick*(v + .5*a*tick)
    if tick <= ramp+cruise:return start + ramp*(v + .5*a*ramp) + peak*(tick-ramp)
    remaining = ramp+cruise+brake-tick
    return target - .5*peak*remaining**2/brake


# Tracking error (commanded - measured) in plain words, for motion results; the limit is in
# ars/base/contracts/robots/tracking.json.
def _size(value, unit, digits):
    value = abs(value)
    return f'{value:.{digits}f} rad ({math.degrees(value):.1f} deg)' if unit == 'rad' else f'{value:.{digits}f} m'


def deviation(errors, units, prefix=''):
    """One sentence per joint whose tracking error exceeds DEVIATION_LIMIT, joined; '' if none."""
    lines = []
    for joint, error in (errors or {}).items():
        unit = (units or {}).get(joint, 'rad')
        if error is not None and abs(error) > DEVIATION_LIMIT[unit]:
            lines.append(f'{prefix}{joint} is {_size(error, unit, 3)} away from its command.')
    return ' '.join(lines)
