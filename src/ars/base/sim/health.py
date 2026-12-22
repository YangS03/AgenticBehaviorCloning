"""Run health grading: OK / DEGRADED / INVALID per world from sampled physics signals (``ars.run-health.v1``).

Pure functions over array-likes. No Newton, Warp or MuJoCo import: the signal hook (per world, on device, copied to the
host every ``every`` control steps) lives in the execution layer; this module only grades what it is given.

Signal rows (one call of :func:`grade_step` per host sample; every array has the world count as first dimension):

====================================  ========  =========  ==============================================================
key                                   dtype     unit       meaning
====================================  ========  =========  ==============================================================
step                                  int       -          control step index
time_s                                float     s          simulated time (dwell rules use the gap between samples)
nonfinite                             int       count      non-finite elements in the state, and robot joint speeds no step resolves
max_body_speed                        float     m/s        largest free-body linear speed
max_body_up_speed                     float     m/s        largest +z speed of a free body that has touched something
max_contact_depth                     float     m          deepest contact involving a free body
deepest_pair                          int (W,2) geom ids   optional; MuJoCo geom ids, named through ``report(names=...)``
contact_count / contact_capacity      int       count      per-world contact count / shared pool size (MJWarp: naconmax = nconmax x W, same on every row)
constraint_count / constraint_capacity int      count      nefc / njmax (reported only)
overflow_events                       int       0/1        1 while the world's overflow bits are set (MJWarp keeps a sticky
                                                           per-world mask cleared by that world's reset; CPU: CONTACTFULL/CNSTRFULL seen)
overflow_bits                         int       mask       optional raw MJWarp overflow bitmask, reported only
joint_limit_excess                    float     m or rad   largest excursion past a joint range (0 = none)
solver_iterations / solver_iterations_cap int   count      iterations used / allowed in the last step
energy_j                              float     J          free-body kinetic + gravitational energy
energy_scale_j                        float     J          optional scale; default |E| at the first sample
robot_contact                         bool      -          optional; passive contact/energy rules resume after settle_s
particle_pass_through                 int       count      cumulative below-rim solid-wall crossings (liquids)
particle_max_speed                    float     m/s        0 when there are no particles
particle_max_edge_stretch             float     ratio      cloth edge length / rest length - 1; 0 without particles
det_downgraded                        bool      -          lane cannot reproduce bit for bit (notice only)
====================================  ========  =========  ==============================================================

Thresholds default to the numbers ARS already uses elsewhere (physics acceptance, rubric PHY-01/02, bounce rule); they
are inputs, never tuned here.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Mapping

import numpy as np

from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_KINDS

SCHEMA = 'ars.run-health.v1'

OK, DEGRADED, INVALID = 0, 1, 2
SEVERITY_NAMES = ('OK', 'DEGRADED', 'INVALID')

# flag name -> (bit, severity)
FLAGS: dict[str, tuple[int, int]] = {
    'PARTICLE_PASS_THROUGH': (1 << 12, INVALID),
    'NONFINITE': (1 << 0, INVALID),
    'SPEED_FAIL': (1 << 1, INVALID),
    'PEN_FAIL': (1 << 2, INVALID),
    'OVERFLOW': (1 << 3, INVALID),
    'CLOTH_BLOWUP': (1 << 4, INVALID),
    'PEN_WARN': (1 << 5, DEGRADED),
    'BOUNCE': (1 << 6, DEGRADED),
    'JOINT_FAIL': (1 << 7, DEGRADED),
    'ENERGY_JUMP': (1 << 8, DEGRADED),
    'UNCONVERGED': (1 << 9, DEGRADED),
    'CLOTH_STRETCH': (1 << 10, DEGRADED),
    'DET_DOWNGRADED': (1 << 11, OK),  # notice
}
FIXES = {
    'PARTICLE_PASS_THROUGH': 'a particle crossed a solid container wall below the rim: inspect wall thickness and substeps',
    'NONFINITE': 'state went non-finite: check masses/inertia, initial overlaps and the time step',
    'SPEED_FAIL': 'a free body exceeded the speed limit: check initial overlap, mass/inertia or an unstable contact',
    'PEN_FAIL': 'a contact stayed deeper than the fail depth: lower the object onto its support, declare stiffer solref/solimp on the pair, check the mesh hull',
    'OVERFLOW': 'contact or constraint capacity overflowed: raise mujoco_nconmax/mujoco_njmax or reduce colliding geoms',
    'CLOTH_BLOWUP': 'cloth edges stretched past the blow-up limit: check particle mass, iterations and contact stiffness',
    'PEN_WARN': 'a contact exceeded the warn depth after settling: declare a stiffer contact or check the collision geometry',
    'BOUNCE': 'a resting body moved upward after settling: check box-box contact path and contact parameters',
    'JOINT_FAIL': 'a joint left its range: check actuator limits, ctrlrange and initial_joints',
    'ENERGY_JUMP': 'passive energy rose without external work: check contact damping, solref and the time step',
    'UNCONVERGED': 'the solver hit its iteration cap repeatedly: raise iterations or soften the stiffest constraint',
    'CLOTH_STRETCH': 'cloth stretched past the warn limit: check tri_ke, load and pinch stiffness',
    'DET_DOWNGRADED': 'CUDA lane: runs are not bit-for-bit repeatable; use the CPU lane for reproducibility',
}


@dataclass(frozen=True)
class Thresholds:
    """Grading thresholds (ARS numbers; see HEALTH-GRADE.md)."""
    settle_s: float = 1.0
    penetration_warn_m: float = 1e-3      # rubric PHY-01
    penetration_fail_m: float = 1e-2      # 10 x PHY-01, dwell applies
    penetration_hard_m: float = 2e-2      # fails at once
    penetration_dwell_s: float = 0.1
    speed_fail_mps: float = 10.0
    bounce_up_mps: float = 1e-3           # rest.bounce_events rule
    joint_excess: float = 1e-3            # m or rad
    energy_gain_rel: float = 0.10
    energy_block_s: float = 0.25
    energy_scale_floor_j: float = 1e-3
    unconverged_steps: int = 10
    cloth_stretch_warn: float = 0.5
    cloth_stretch_fail: float = 5.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class HealthState:
    """Per-world accumulators; reset per world with :func:`reset`."""
    worlds: int
    severity: np.ndarray = field(init=False)
    flags: np.ndarray = field(init=False)
    first_step: np.ndarray = field(init=False)
    first_flag: np.ndarray = field(init=False)
    first_value: np.ndarray = field(init=False)
    first_time: np.ndarray = field(init=False)
    pen_deep_s: np.ndarray = field(init=False)
    unconverged_run: np.ndarray = field(init=False)
    energy_scale: np.ndarray = field(init=False)
    energy_block_start: np.ndarray = field(init=False)
    energy_block_max: np.ndarray = field(init=False)
    energy_floor: np.ndarray = field(init=False)
    energy_blocks: np.ndarray = field(init=False)
    last_robot_contact: np.ndarray = field(init=False)
    last_time: np.ndarray = field(init=False)
    last_step: np.ndarray = field(init=False)
    last_deep: np.ndarray = field(init=False)
    samples: np.ndarray = field(init=False)
    overflow_bits: np.ndarray = field(init=False)
    measures: dict[str, np.ndarray] = field(init=False)
    pairs: np.ndarray = field(init=False)
    joints: np.ndarray = field(init=False)

    MEASURES = ('max_contact_depth', 'max_body_speed', 'max_body_up_speed', 'overflow_samples', 'nacon', 'contact_capacity',
                'constraint_count', 'constraint_capacity', 'nonfinite',
                'joint_limit_excess', 'energy_gain_rel', 'unconverged_steps', 'particle_max_speed', 'particle_max_edge_stretch', 'particle_penetration_m',
                'particle_surface_excess_m', 'cloth_intersecting_triangles')

    def __post_init__(self):
        w = self.worlds
        self.severity = np.zeros(w, np.int8)
        self.flags = np.zeros(w, np.int64)
        self.first_step = np.full(w, -1, np.int64)
        self.first_flag = np.zeros(w, np.int64)
        self.first_value = np.zeros(w, np.float64)
        self.first_time = np.zeros(w, np.float64)
        self.pen_deep_s = np.zeros(w, np.float64)
        self.unconverged_run = np.zeros(w, np.int64)
        self.energy_scale = np.full(w, np.nan)
        self.energy_block_start = np.full(w, np.nan)
        self.energy_block_max = np.full(w, -np.inf)
        self.energy_floor = np.full(w, np.inf)
        self.energy_blocks = np.zeros(w, np.int64)
        self.last_robot_contact = np.full(w, -np.inf)
        self.last_time = np.full(w, np.nan)
        self.last_step = np.full(w, -1, np.int64)
        self.last_deep = np.zeros(w, bool)
        self.samples = np.zeros(w, np.int64)
        self.measures = {k: np.zeros(w, np.float64) for k in self.MEASURES}
        self.overflow_bits = np.zeros(w, np.int64)
        self.pairs = np.full((w, 2), -1, np.int64)
        self.joints = np.full(w, -1, np.int64)


def reset(state: HealthState, mask: Any = None) -> HealthState:
    """Reset the accumulators of the worlds selected by ``mask`` (all worlds when None)."""
    fresh = HealthState(state.worlds)
    sel = np.ones(state.worlds, bool) if mask is None else np.asarray(mask, bool)
    for name in ('severity', 'flags', 'first_step', 'first_flag', 'first_value', 'first_time', 'pen_deep_s', 'unconverged_run',
                 'energy_scale', 'energy_block_start', 'energy_block_max', 'energy_floor', 'energy_blocks', 'last_robot_contact', 'last_time', 'last_step', 'last_deep', 'samples', 'overflow_bits', 'pairs', 'joints'):
        getattr(state, name)[sel] = getattr(fresh, name)[sel]
    for k in state.measures:
        state.measures[k][sel] = 0.0
    return state


def _col(row: Mapping[str, Any], key: str, worlds: int, default: float = 0.0, dtype=np.float64) -> np.ndarray:
    value = row.get(key)
    if value is None:
        return np.full(worlds, default, dtype)
    arr = np.asarray(value, dtype=dtype).reshape(-1)
    if arr.shape[0] == 1 and worlds > 1:
        arr = np.repeat(arr, worlds)
    if arr.shape[0] != worlds:
        raise ValueError(f'{key}: expected {worlds} worlds, got {arr.shape[0]}')
    return arr


def _raise(state: HealthState, flag: str, mask: np.ndarray, value: np.ndarray, step: np.ndarray, time_s: np.ndarray, pair=None, joint=None) -> None:
    bit, severity = FLAGS[flag]
    mask = np.asarray(mask, bool)
    if not mask.any():
        return
    state.flags[mask] |= bit
    if severity > OK:
        np.maximum(state.severity, np.where(mask, severity, 0).astype(np.int8), out=state.severity)
        first = mask & (state.first_step < 0) if severity == INVALID else mask & (state.first_step < 0) & (state.severity <= DEGRADED)
        # the first INVALID flag replaces an earlier DEGRADED first_failure
        upgrade = mask & (severity == INVALID) & (state.first_flag != 0) & np.isin(state.first_flag, [b for n, (b, s) in FLAGS.items() if s == DEGRADED])
        sel = first | upgrade
        state.first_step[sel] = step[sel]
        state.first_flag[sel] = bit
        state.first_value[sel] = value[sel]
        state.first_time[sel] = time_s[sel]
        state.pairs[sel] = -1 if pair is None else pair[sel]
        state.joints[sel] = -1 if joint is None else joint[sel]


def grade_step(row: Mapping[str, Any], state: HealthState, thresholds: Thresholds = Thresholds()) -> HealthState:
    """Fold one host sample (every ``every`` control steps) into ``state``. Returns ``state``."""
    w, th = state.worlds, thresholds
    step = _col(row, 'step', w, 0, np.int64)
    t = _col(row, 'time_s', w, 0.0)
    dt = np.where(np.isnan(state.last_time), 0.0, t - state.last_time)
    robot = _col(row, 'robot_contact', w, 0, np.int64) > 0
    state.last_robot_contact[robot] = t[robot]
    passive = ~robot & (t - state.last_robot_contact >= th.settle_s)
    settled = (t >= th.settle_s) & passive
    state.samples += 1

    nonfinite = _col(row, 'nonfinite', w, 0, np.int64)
    _raise(state, 'NONFINITE', nonfinite > 0, nonfinite.astype(float), step, t)
    state.measures['nonfinite'] = np.maximum(state.measures['nonfinite'], nonfinite)
    if 'particle_pass_through' in row:
        crossings = _col(row, 'particle_pass_through', w, 0, np.int64)
        _raise(state, 'PARTICLE_PASS_THROUGH', crossings > 0, crossings.astype(float), step, t)

    speed = _col(row, 'max_body_speed', w)
    _raise(state, 'SPEED_FAIL', speed > th.speed_fail_mps, speed, step, t)
    state.measures['max_body_speed'] = np.maximum(state.measures['max_body_speed'], speed)

    depth = _col(row, 'max_contact_depth', w)
    deep = depth > th.penetration_fail_m
    state.pen_deep_s = np.where(deep & state.last_deep, state.pen_deep_s + dt, 0.0)
    state.last_deep = deep
    pair = np.asarray(row['deepest_pair'], np.int64).reshape(w, 2) if row.get('deepest_pair') is not None else None
    _raise(state, 'PEN_FAIL', (deep & (state.pen_deep_s >= th.penetration_dwell_s)) | (depth > th.penetration_hard_m), depth, step, t, pair)
    _raise(state, 'PEN_WARN', settled & (depth > th.penetration_warn_m), depth, step, t, pair)
    better = depth > state.measures['max_contact_depth']
    state.measures['max_contact_depth'] = np.where(better, depth, state.measures['max_contact_depth'])

    overflow = _col(row, 'overflow_events', w, 0, np.int64)
    _raise(state, 'OVERFLOW', overflow > 0, overflow.astype(float), step, t)
    state.measures['overflow_samples'] += (overflow > 0)
    state.overflow_bits |= _col(row, 'overflow_bits', w, 0, np.int64)
    counts = _col(row, 'nacon', w) if 'nacon' in row else _col(row, 'contact_count', w).sum()
    state.measures['nacon'] = np.maximum(state.measures['nacon'], counts)
    for key in ('contact_capacity', 'constraint_count', 'constraint_capacity'):
        state.measures[key] = np.maximum(state.measures[key], _col(row, key, w))

    up = _col(row, 'max_body_up_speed', w)
    _raise(state, 'BOUNCE', settled & (up > th.bounce_up_mps), up, step, t)
    state.measures['max_body_up_speed'] = np.maximum(state.measures['max_body_up_speed'], up)

    excess = _col(row, 'joint_limit_excess', w)
    _raise(state, 'JOINT_FAIL', excess > th.joint_excess, excess, step, t, joint=_col(row, 'limit_joint', w, -1, np.int64))
    state.measures['joint_limit_excess'] = np.maximum(state.measures['joint_limit_excess'], excess)

    iters = _col(row, 'solver_iterations', w, 0, np.int64)
    cap = _col(row, 'solver_iterations_cap', w, 0, np.int64)
    capped = (cap > 0) & (iters >= cap)
    gap = np.where((state.last_step >= 0) & (dt > 0), step - state.last_step, 0)
    state.unconverged_run = np.where(capped, np.where(state.unconverged_run > 0,
        state.unconverged_run + gap, 1), 0)
    _raise(state, 'UNCONVERGED', state.unconverged_run >= th.unconverged_steps, state.unconverged_run.astype(float), step, t)
    state.measures['unconverged_steps'] = np.maximum(state.measures['unconverged_steps'], state.unconverged_run)

    if row.get('energy_j') is not None:
        energy = _col(row, 'energy_j', w)
        scale = _col(row, 'energy_scale_j', w, np.nan)
        first = np.isnan(state.energy_scale)
        state.energy_scale[first] = np.where(np.isnan(scale), np.maximum(np.abs(energy), th.energy_scale_floor_j), scale)[first]
        state.energy_block_start[first] = t[first]
        state.energy_block_max = np.maximum(state.energy_block_max, energy)
        ended = t - state.energy_block_start >= th.energy_block_s
        # the floor is the lowest block maximum since reset; the first block only seeds it
        state.energy_floor[ended] = np.minimum(state.energy_floor[ended], state.energy_block_max[ended])
        state.energy_blocks[ended] += 1
        state.energy_block_start[ended] = t[ended]
        state.energy_block_max[ended] = energy[ended]
        state.energy_floor[robot] = np.inf
        state.energy_blocks[robot] = 0
        state.energy_block_start[robot] = t[robot]
        state.energy_block_max[robot] = energy[robot]
        gain = (energy - state.energy_floor) / state.energy_scale
        judged = (state.energy_blocks >= 1) & passive & np.isfinite(gain)
        _raise(state, 'ENERGY_JUMP', judged & (gain > th.energy_gain_rel), gain, step, t)
        state.measures['energy_gain_rel'] = np.maximum(state.measures['energy_gain_rel'], np.where(judged, gain, 0.0))

    particle_depth = _col(row, 'particle_penetration_m', w)
    _raise(state, 'PEN_FAIL', particle_depth > th.penetration_hard_m, particle_depth, step, t)
    excess = _col(row, 'particle_surface_excess_m', w)
    triangles = _col(row, 'cloth_intersecting_triangles', w)
    _raise(state, 'PEN_FAIL', excess > 0., particle_depth, step, t)
    _raise(state, 'PEN_FAIL', triangles > 0, triangles, step, t)
    state.measures['particle_penetration_m'] = np.maximum(state.measures['particle_penetration_m'], particle_depth)
    state.measures['particle_surface_excess_m'] = np.maximum(state.measures['particle_surface_excess_m'], excess)
    state.measures['cloth_intersecting_triangles'] = np.maximum(state.measures['cloth_intersecting_triangles'], triangles)
    pspeed = _col(row, 'particle_max_speed', w)
    state.measures['particle_max_speed'] = np.maximum(state.measures['particle_max_speed'], pspeed)
    stretch = _col(row, 'particle_max_edge_stretch', w)
    _raise(state, 'CLOTH_BLOWUP', stretch > th.cloth_stretch_fail, stretch, step, t)
    _raise(state, 'CLOTH_STRETCH', stretch > th.cloth_stretch_warn, stretch, step, t)
    state.measures['particle_max_edge_stretch'] = np.maximum(state.measures['particle_max_edge_stretch'], stretch)

    det = _col(row, 'det_downgraded', w, 0, np.int64) > 0
    _raise(state, 'DET_DOWNGRADED', det, det.astype(float), step, t)

    state.last_time = t
    state.last_step = step
    return state


def flag_names(bits: int) -> list[str]:
    return [name for name, (bit, _) in FLAGS.items() if bits & bit]


def report(state: HealthState, thresholds: Thresholds = Thresholds(), *, names: Mapping[int, str] | None = None) -> dict[str, Any]:
    """Serialise ``state`` as ``ars.run-health.v1`` (worst world first in the summary)."""
    worst = int(state.severity.max()) if state.worlds else OK
    all_bits = int(np.bitwise_or.reduce(state.flags)) if state.worlds else 0
    flags = [f for f in flag_names(all_bits) if FLAGS[f][1] > OK]
    notices = [f for f in flag_names(all_bits) if FLAGS[f][1] == OK]
    per_world = []
    for i in range(state.worlds):
        entry = dict(world=i, severity=SEVERITY_NAMES[int(state.severity[i])], flags=[f for f in flag_names(int(state.flags[i])) if FLAGS[f][1] > OK])
        if state.first_step[i] >= 0:
            fn = flag_names(int(state.first_flag[i]))
            entry['first_failure'] = dict(flag=fn[0] if fn else None, step=int(state.first_step[i]), time_s=float(state.first_time[i]), value=float(state.first_value[i]))
        entry['overflow_bits'] = int(state.overflow_bits[i])
        entry['overflow_kinds'] = [name for bit, name in MUJOCO_CAPACITY_KINDS.items()
                                   if state.overflow_bits[i] & bit and state.measures['contact_capacity'][i]]
        entry['peak_nefc'] = int(state.measures['constraint_count'][i])
        entry['njmax'] = int(state.measures['constraint_capacity'][i])
        per_world.append(entry)
    first = None
    failed = [e for e in per_world if 'first_failure' in e]
    if failed:
        e = min(failed, key=lambda e: e['first_failure']['step'])
        first = dict(e['first_failure'], world=e['world'])
        joint = int(state.joints[e['world']])
        if joint >= 0:first['joint'] = joint
        pair = state.pairs[e['world']]
        if (pair >= 0).any():
            first['pair'] = [names.get(int(p), int(p)) if names else int(p) for p in pair]
    measures = {
        'max_contact_depth_m': float(state.measures['max_contact_depth'].max()),
        'max_body_speed_mps': float(state.measures['max_body_speed'].max()),
        'max_body_up_speed_mps': float(state.measures['max_body_up_speed'].max()),
        'overflow_samples': int(state.measures['overflow_samples'].sum()),
        'overflow_bits': int(np.bitwise_or.reduce(state.overflow_bits)),
        'peak_nacon': int(state.measures['nacon'].max()),
        'naconmax': int(state.measures['contact_capacity'].max()),
        'peak_nefc': int(state.measures['constraint_count'].max()),
        'njmax': int(state.measures['constraint_capacity'].max()),
        'nonfinite': int(state.measures['nonfinite'].max()),
        'joint_limit_excess': float(state.measures['joint_limit_excess'].max()),
        'energy_gain_rel': float(state.measures['energy_gain_rel'].max()),
        'unconverged_steps': int(state.measures['unconverged_steps'].max()),
        'particle_surface_excess_m': float(state.measures['particle_surface_excess_m'].max()),
        'cloth_intersecting_triangles': int(state.measures['cloth_intersecting_triangles'].max()),
        'particle_penetration_m': float(state.measures['particle_penetration_m'].max()),
        'particle_max_speed_mps': float(state.measures['particle_max_speed'].max()),
        'particle_max_edge_stretch': float(state.measures['particle_max_edge_stretch'].max()),
    } if state.worlds else {}
    return dict(schema=SCHEMA, worlds=int(state.worlds), samples=int(state.samples.max()) if state.worlds else 0,
                settle_s=thresholds.settle_s, severity=SEVERITY_NAMES[worst], flags=flags, notices=notices, first_failure=first,
                measures=measures, thresholds=dict(ref='PHY-09', **thresholds.as_dict()),
                fixes=[f'{f}: {FIXES[f]}' for f in flags], per_world=per_world)


def grade(rows: Iterable[Mapping[str, Any]], worlds: int = 1, thresholds: Thresholds = Thresholds(), *, names: Mapping[int, str] | None = None) -> dict[str, Any]:
    """Grade a whole sampled stream (an iterable of signal rows) and return the ``ars.run-health.v1`` report."""
    state = HealthState(worlds)
    for row in rows:
        grade_step(row, state, thresholds)
    return report(state, thresholds, names=names)
