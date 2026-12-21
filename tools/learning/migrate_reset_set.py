"""Rewrite ars.reset-set.v1 / v2 / v3 manifests (reset_set.json) as ars.reset-set.v4, keeping their rows:

    python tools/learning/migrate_reset_set.py --names-from SRC FILE [FILE ...]  # rewrite in place, print old -> new sha
    python tools/learning/migrate_reset_set.py --names-from SRC --out DIR FILE   # write DIR/reset_set.json + its states
    python tools/learning/migrate_reset_set.py --check FILE [FILE ...]           # exit 1 if any file is not v4

SRC names the simulation the rows are of: an ars.task.v1 file (its scene compiled on CPU, FleetBackend's names:
world.physics.probes.inspection.state_names) or a MuJoCo model (.mjb / .xml; init_state.recordings.mujoco_layout).

v1 -> v2: v2 states per row what kind of state it is (index[].state). v1 builders wrote every row at rest with zero
velocities; rows added with velocities (expert-state rows merged into a set) are moving states. So a row is `dynamic`
when its body_qd or joint_qd has a nonzero entry, else `rest`.
v2 -> v3: trajectory time is continuous. Each row's provenance.t_norm becomes provenance.tau; provenance.time_bin
(and time_bin_equal) are dropped, as are the bin layout parameters (bins, bin_edges_s) of the trajectory family.
v3 -> v4: layout.names (bodies, joints with widths, actuators) from SRC; its widths must be the set's.
states.npz is unchanged. The reset set's SHA-256 changes: an rl-task that names the old one (init_state.reset_set)
must name the printed new one. v4 reads no older schema (base.contracts.learning.reset_set).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from ars.base.contracts.learning.reset_set import SCHEMA, reset_set_sha256, validate_reset_set

REPO = Path(__file__).resolve().parents[2]
V1, V2, V3 = 'ars.reset-set.v1', 'ars.reset-set.v2', 'ars.reset-set.v3'
BIN_PROVENANCE = ('time_bin', 'time_bin_equal')
BIN_PARAMS = ('bins', 'bin_edges_s')


def _v2(manifest, states):
    count = len(manifest['index'])
    moving = np.zeros(count, bool)
    for column in ('body_qd', 'joint_qd'):
        if column in states and states[column].size:
            moving |= np.any(np.asarray(states[column]).reshape(count, -1) != 0, axis=1)
    index = [dict(record, state='dynamic' if moving[i] else 'rest') for i, record in enumerate(manifest['index'])]
    return dict(manifest, schema=V2, index=index)


def _v3(manifest):
    index = []
    for record in manifest['index']:
        provenance = {k: v for k, v in record['provenance'].items() if k not in BIN_PROVENANCE and k != 't_norm'}
        if 't_norm' in record['provenance']:
            provenance['tau'] = record['provenance']['t_norm']
        index.append(dict(record, provenance=provenance))
    families = {name: dict(spec, params={k: v for k, v in spec.get('params', {}).items() if k not in BIN_PARAMS})
                for name, spec in manifest['families'].items()}
    return dict(manifest, schema=V3, index=index, families=families)


def migrate(manifest, states, names=None):
    """The v4 form of a v1/v2/v3 manifest whose rows are `states` (npz mapping) on a simulation with layout names
    `names` (layout.names form); a v4 manifest is returned unchanged."""
    if manifest.get('schema') == SCHEMA:
        return manifest
    if manifest.get('schema') not in (V1, V2, V3):
        raise ValueError(f'not a reset set: schema {manifest.get("schema")!r}')
    if names is None:
        raise ValueError('a v4 reset set needs layout names: give the simulation (--names-from)')
    if manifest['schema'] == V1:
        manifest = _v2(manifest, states)
    if manifest['schema'] == V2:
        manifest = _v3(manifest)
    return validate_reset_set(dict(manifest, schema=SCHEMA, layout=dict(manifest['layout'], names=names)))


def names_from(source):
    """layout.names of the simulation `source` names: an ars.task.v1 file or a MuJoCo model."""
    source = Path(source)
    if source.suffix in ('.mjb', '.xml'):
        import mujoco
        from ars.app.learning.init_state.recordings import mujoco_layout
        model = (mujoco.MjModel.from_binary_path if source.suffix == '.mjb' else mujoco.MjModel.from_xml_path)(str(source))
        return mujoco_layout(model).to_dict()['names']
    from ars.base.records.artifacts import RunContext   # compile cache: ARS_CACHE_ROOT or the artifact home's
    from ars.base.tasks.definition import load_task
    from ars.world.physics.probes.inspection import state_names
    from ars.world.scene.compiler import compile_scene
    context = RunContext.create(task_id='migrate-reset-set', candidate_commit='0' * 40, repository=REPO)
    execution = compile_scene(load_task(source).scene, device='cpu', use_cuda_graph=False, cache=context.cache)
    try:
        return state_names(execution)
    finally:
        getattr(execution, 'close', lambda: None)()


def main(argv):
    check = argv[:1] == ['--check']
    argv = argv[1:] if check else argv
    options = {}
    while argv[:1] in (['--names-from'], ['--out']):
        options[argv[0]], argv = argv[1], argv[2:]
    if options.get('--out') and len(argv) != 1:
        raise SystemExit('--out takes one FILE')
    names = None
    stale = []
    for name in argv:
        path = Path(name)
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('schema') == SCHEMA:
            continue
        stale.append(name)
        if check:
            continue
        old = manifest.get('schema')
        if names is None and '--names-from' in options:
            names = names_from(options['--names-from'])
        with np.load(path.parent / manifest['states']['path']) as states:
            new = migrate(manifest, states, names)
        rows = sum(r['state'] == 'dynamic' for r in new['index'])
        timed = sum('tau' in r['provenance'] for r in new['index'])
        if options.get('--out'):   # a new copy: the manifest and its states; the source stays as it is
            out = Path(options['--out'])
            if (out / 'reset_set.json').exists():
                raise SystemExit(f'{out}/reset_set.json exists')
            (out / new['states']['path']).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path.parent / manifest['states']['path'], out / new['states']['path'])
            path = out / 'reset_set.json'
        path.write_text(json.dumps(new, indent=1, sort_keys=True), encoding='utf-8')
        print(f'{name}: {old} -> {SCHEMA}, {rows} dynamic and {timed} with tau of {len(new["index"])} rows, '
              f'sha256 {reset_set_sha256(new)}')
    print(('stale: ' if check else 'migrated: ') + (', '.join(stale) or 'none'))
    return 1 if check and stale else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
