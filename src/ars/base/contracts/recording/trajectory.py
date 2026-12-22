"""Expert trajectories: canonical header and published per-world samples, without engine imports."""
import hashlib
import json
import math
import re

SCHEMA = 'ars.trajectory.v1'
FIELDS = {'schema', 'trajectory_id', 'scene_file_id', 'scene_sha256', 'task_sha256', 'plan_id', 'code_commit',
          'source', 'outcome', 'control_dt_s', 'count', 't_s', 'max_gap_s', 'samples', 'health', 'initial', 'segment', 'agent_log'}


def trajectory_id(header):
    """SHA-256 of canonical JSON excluding the identity itself."""
    value = {k: v for k, v in header.items() if k != 'trajectory_id'}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_trajectory(header, states, samples_sha256):
    """Validate the envelope, payload hash, simulation clock and body identity."""
    required = FIELDS - {'health', 'initial', 'segment', 'agent_log'}
    if set(header) - FIELDS or required - set(header) or header['schema'] != SCHEMA:
        raise ValueError('trajectory header must be ars.trajectory.v1')
    for key in ('scene_file_id', 'scene_sha256', 'task_sha256', 'plan_id', 'code_commit'):
        value = header[key]
        if value is None and key == 'plan_id':
            continue
        if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{40}' if key == 'code_commit' else '[0-9a-f]{64}', value):
            raise ValueError('invalid trajectory ' + key)
    if header['trajectory_id'] != trajectory_id(header):
        raise ValueError('trajectory header hash mismatch')
    if header['samples']['sha256'] != samples_sha256:
        raise ValueError('trajectory samples hash mismatch')
    times = header['t_s']
    if (not states or header['count'] != len(states) or len(times) != len(states) or times[0] != 0
            or any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('trajectory times must increase from zero, one per sample')
    if header['control_dt_s'] <= 0 or not math.isfinite(header['control_dt_s']):
        raise ValueError('trajectory control_dt_s must be positive')
    if header['max_gap_s'] != max((b - a for a, b in zip(times, times[1:])), default=0.):
        raise ValueError('trajectory max_gap_s differs from t_s')
    if any(s['schema'] not in ('ars.robot-state.v6', 'ars.robot-particle-state.v1', 'ars.world-state.v3') for s in states):
        raise ValueError('trajectory needs published per-world states')
    if any(s['body_names'] != states[0]['body_names'] for s in states):
        raise ValueError('trajectory sample bodies differ')
    if any('usage' in s for s in states):
        raise ValueError('session usage belongs in trajectory source')
    if any(abs(s['time_s'] - states[0]['time_s'] - t) > 1e-9 for s, t in zip(states, times)):
        raise ValueError('trajectory times differ from simulation time')
    source = header['source']
    if source['kind'] not in ('agent', 'replay') or not {'tier', 'role', 'usage', 'episode_id'} <= source.keys():
        raise ValueError('trajectory source needs kind, tier, role, usage and episode_id')
    if not {'state', 'reason', 'step', 'goal_results'} <= header['outcome'].keys():
        raise ValueError('trajectory outcome needs state, reason, step and goal_results')
    segment = header.get('segment')
    if segment is not None:
        fields = {'kind', 'source', 'range', 'start_origin', 'curator', 'label', 'reason',
                  'end_evidence', 'hints', 'student'}
        if (set(segment) - fields
                or ('kind' in segment and segment['kind'] not in ('full', 'subgoal', 'trace'))):
            raise ValueError('invalid trajectory segment provenance')
        if 'range' in segment:
            span = segment['range']
            for start, end in (('t_start_s', 't_end_s'), ('step_start', 'step_end')):
                if span[start] < 0 or span[end] <= span[start]:
                    raise ValueError('invalid trajectory segment range')
    return header
