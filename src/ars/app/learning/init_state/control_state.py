# SPDX-License-Identifier: Apache-2.0
"""The recorded interpolation state of a reset set's moving rows (optional states.npz arrays, base.contracts.learning.reset_set).

A dynamic row taken from an expert trajectory starts mid-motion: the control stack (world.physics.control.setpoints)
was ramping toward a commanded waypoint that the ctrl column alone does not hold. ``control_state`` keeps, per row
and channel, the recorded (start, goal, step, steps, q, v) of the sample the row was taken from (provenance
trajectory_sha256 + sample; NaN for every other row), ``control_channels`` the channel names (the trajectory's
joint_target_channels). RL resets continue that ramp (tasks.goal.env.RLEnv). journal.assemble adds the arrays to every
build whose spec names trajectories; ``python -m ars.app.learning.init_state.control_state <reset_set.json> <out_dir>
<trajectory.json>...`` adds them to an existing set (a new set: states.npz and its sha256 change).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

FIELDS = ('start', 'goal', 'step', 'steps', 'q', 'v')


def trajectory_paths(spec, spec_dir=None):
    """The trajectory files a reset-set spec names (every family's ``trajectories``), in order, without repeats; a
    relative name is relative to ``spec_dir`` (the spec's directory, as the build reads them; None: as given)."""
    out = []
    for params in (spec or {}).get('families', {}).values():
        for name in params.get('trajectories') or ():
            path = str(Path(spec_dir) / name) if spec_dir is not None else name
            if path not in out:
                out.append(path)
    return out


def columns(index, trajectories):
    """(control_state (rows, channels, len(FIELDS)) float32 with NaN rows, channel names) of a manifest index, or
    (None, None) when no row comes from a sample with a recorded control state."""
    from ars.app.learning.init_state import trajectories as T
    recorded = {}
    for path in trajectories:
        samples, digest = T.load(path)
        recorded[digest] = samples
    out, names = None, None
    for i, row in enumerate(index):
        p = row.get('provenance') or {}
        samples = recorded.get(p.get('trajectory_sha256'))
        if row['state'] != 'dynamic' or samples is None or 'sample' not in p:
            continue
        sample = samples[p['sample']]
        if abs(sample['t_s'] - p['t_s']) > 1e-6:
            raise ValueError(f'reset row {i}: sample {p["sample"]} is at t {sample["t_s"]}, provenance t_s {p["t_s"]}')
        state = sample['state'].get('control_state')
        if state is None:
            continue
        channels = list(sample['state']['joint_target_channels'])
        if out is None:
            out, names = np.full((len(index), len(channels), len(FIELDS)), np.nan, np.float32), channels
        if channels != names:
            raise ValueError(f'reset row {i}: control channels {channels} differ from {names}')
        out[i] = np.stack([np.asarray(state[f], np.float32) for f in FIELDS], 1)
    return out, names


def add(arrays, index, trajectories):
    """arrays (states.npz members) plus control_state / control_channels when any row has a recorded control state."""
    state, names = columns(index, trajectories)
    if state is None:
        return arrays
    return dict(arrays, control_state=state, control_channels=np.asarray(names))


def attach(manifest_path, out, trajectories):
    """Write ``out``/reset_set.json + states.npz: the set at ``manifest_path`` with the control-state arrays added.
    Returns the new manifest (its states.sha256 changes; every other field is kept)."""
    from ars.base.contracts.learning.reset_set import validate_reset_set
    from ars.app.learning.init_state.journal import write_npz
    manifest_path, out = Path(manifest_path), Path(out)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    with np.load(manifest_path.parent / manifest['states']['path']) as data:
        arrays = {k: data[k] for k in data.files if k not in ('control_state', 'control_channels')}
    arrays = add(arrays, manifest['index'], trajectories)
    if 'control_state' not in arrays:
        raise ValueError('no reset row comes from a trajectory sample with a recorded control state')
    out.mkdir(parents=True, exist_ok=True)
    manifest['states'] = dict(manifest['states'], path='states.npz', sha256=write_npz(out / 'states.npz', arrays))
    manifest = validate_reset_set(manifest)
    (out / 'reset_set.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    for name in ('report.json', 'resets-spec.json'):
        if (manifest_path.parent / name).exists() and manifest_path.parent != out:
            shutil.copyfile(manifest_path.parent / name, out / name)
    return manifest


if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit('usage: python -m ars.app.learning.init_state.control_state <reset_set.json> <out_dir> <trajectory.json>...')
    from ars.base.contracts.learning.reset_set import reset_set_sha256
    m = attach(sys.argv[1], sys.argv[2], sys.argv[3:])
    rows = int(np.isfinite(np.load(Path(sys.argv[2]) / 'states.npz')['control_state'][:, 0, 0]).sum())
    print(json.dumps(dict(reset_set_sha256=reset_set_sha256(m), states_sha256=m['states']['sha256'], rows_with_control_state=rows)))
