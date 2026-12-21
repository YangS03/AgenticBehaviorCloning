"""Critical moments of an expert trajectory, from its recorded poses alone (no task numbers).

A moment is where the expert's contact situation changes: the gripper starts closing or opening, an object starts or
stops following the fingers (attached), or an object moves on its own (pushed, tipping, sliding). Reset rows are
taken densely around these moments (trajectories.ResetSources, params.events): they are short, and a policy that has
not seen them cannot recover from them.

    aperture rate: |d aperture/dt| > APERTURE_RATE_M_S starts a closing or opening phase
    moving:        object speed > MOVING_M_S
    attached:      moving and its speed relative to the fingers < ATTACHED_FRACTION of its own speed
                   (majority over ATTACH_SMOOTH samples); follows() is the same test in the TCP frame, per sample,
                   which decides the held objects of trajectory frames (trajectories.held_frames)
    free motion:   moving and not attached (majority over FREE_SMOOTH samples)

A window of +-PAD_S is put around every change; overlapping windows merge. Speeds are smoothed over SPEED_SMOOTH
samples.
"""
import numpy as np

APERTURE_RATE_M_S = .02
MOVING_M_S = .005
ATTACHED_FRACTION = .3
SPEED_SMOOTH, ATTACH_SMOOTH, FREE_SMOOTH = 5, 21, 11
SPEED_SMOOTH_S = .05  # follows(): speeds smoothed over this time (SPEED_SMOOTH samples at 100 Hz)
PAD_S = .25
STRIDE_S = .05  # reset rows inside the windows: every STRIDE_S of trajectory time, 20 Hz (params.events.stride_s)


def params(request):
    """trajectory.events: True (defaults) or {stride_s}."""
    request = {} if request is True else dict(request)
    if set(request) - {'stride_s'} or not request.get('stride_s', STRIDE_S) > 0:
        raise ValueError('trajectory.events: true or {stride_s > 0}')
    return {'stride_s': STRIDE_S, **request}


def _smooth(x, k):
    k = max(1, min(k, len(x)))   # a recording shorter than the kernel keeps its length
    return np.convolve(x, np.ones(k) / k, mode='same')


def _changes(flags):
    """Indices where a flag sequence changes value."""
    return [k for k in range(1, len(flags)) if flags[k] != flags[k - 1]]


def follows(times, anchor, points):
    """(moving, attached) per sample of a body point and the frame that may carry it: times (n,), anchor poses (n, 7)
    (position, quaternion xyzw), points (n, 3) in the world. moving: the point or the anchor moves faster than
    MOVING_M_S; attached: moving, and the point's speed in the anchor frame is under ATTACHED_FRACTION of the faster of
    the two (speeds smoothed over SPEED_SMOOTH_S of the recording). Motion only, no contacts: fingers, suction and hooks alike."""
    from scipy.spatial.transform import Rotation
    times, anchor, points = np.asarray(times, float), np.asarray(anchor, float), np.asarray(points, float)
    local = Rotation.from_quat(anchor[:, 3:]).inv().apply(points - anchor[:, :3])
    smooth = max(1, round(SPEED_SMOOTH_S / float(np.median(np.diff(times)))))

    def speed(x):
        return _smooth(np.linalg.norm(np.gradient(x, times, axis=0), axis=1), smooth)
    fastest = np.maximum(speed(points), speed(anchor[:, :3]))
    moving = fastest > MOVING_M_S
    return moving, moving & (speed(local) < ATTACHED_FRACTION * fastest)


def moments(times, aperture, fingers, objects):
    """[(t_s, kind)] of a trajectory: times (n,), finger aperture (n,) or None, finger centre (n, 3), object positions
    (n, objects, 3)."""
    times = np.asarray(times, float)
    dt = float(np.median(np.diff(times)))
    fingers = np.asarray(fingers, float)
    found = []
    if aperture is not None:
        rate = _smooth(np.gradient(np.asarray(aperture, float), dt), SPEED_SMOOTH)
        phase = np.where(rate < -APERTURE_RATE_M_S, -1, np.where(rate > APERTURE_RATE_M_S, 1, 0))
        found += [(times[k], 'close' if phase[k] < 0 else 'open') for k in _changes(phase) if phase[k] != 0]
    for position in np.moveaxis(np.asarray(objects, float), 1, 0):
        speed = _smooth(np.linalg.norm(np.gradient(position, dt, axis=0), axis=1), SPEED_SMOOTH)
        relative = _smooth(np.linalg.norm(np.gradient(position - fingers, dt, axis=0), axis=1), SPEED_SMOOTH)
        moving = speed > MOVING_M_S
        attached = _smooth((moving & (relative < ATTACHED_FRACTION * np.maximum(speed, 1e-9))).astype(float),
                           ATTACH_SMOOTH) > .5
        free = _smooth((moving & ~attached).astype(float), FREE_SMOOTH) > .5
        found += [(times[k], 'attach' if attached[k] else 'detach') for k in _changes(attached)]
        found += [(times[k], 'free_start' if free[k] else 'free_end') for k in _changes(free)]
    return sorted(found)


def windows(times, aperture, fingers, objects, pad_s=PAD_S):
    """Merged [start, end] time windows (s) of +-pad_s around every moment, clipped to the trajectory."""
    out = []
    for t, _ in moments(times, aperture, fingers, objects):
        start, end = max(t - pad_s, times[0]), min(t + pad_s, times[-1])
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [tuple(w) for w in out]
