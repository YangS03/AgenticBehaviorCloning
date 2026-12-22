"""Settle a scene copy and keep its authoritative rigid or coupled start."""
import json
import os
from pathlib import Path

import numpy as np

from ars.base.process.stability import coupled_scene
from ars.base.project.stability import apply_settled
from ars.base.records.artifacts import RunContext, artifact_home
from ars.base.records.checkpoint.store import scene_start_device
from ars.agent_workflows_verified.rubric.loader import RUBRIC_DIR


def _positions(state):
    result = {}
    for i in state['free_root_bodies']:
        result.setdefault(state['body_names'][i].split('/')[0], state['body_q'][i][:3])
    for span in state.get('rod_spans', ()):
        rows = state['body_q'][span['start']:span['end']]
        result[span['name']] = np.mean(np.asarray(rows)[:, :3], axis=0).tolist()
    for span in state.get('particle_spans', ()):
        points = state['particle_q'][span['start']:span['end']]
        result[span['name']] = np.mean(points, axis=0).tolist()
    return result


def _rollout(scene, raw, commit, device, limits, cache):
    from types import SimpleNamespace
    from ars.app.runtime.media.run import run
    from ars.agent_workflows_verified.checks.ars import coupled_rest
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    if raw.get('initial_checkpoint'):
        config = load_project(scene)[0]
        ex = compile_scene(config, device=device, cache=cache, use_cuda_graph=False)
        try:
            return None, _positions(ex.snapshot()), {}
        finally:
            ex.close()
    ctx = RunContext.create(task_id='settle-start', candidate_commit=commit)
    steps = limits['ARS-03']['steps']
    from ars.world.physics.probes.settled_pose import settled_pose
    coupled = coupled_scene(raw)
    report = run(scene, ctx, device=device, steps=steps, use_cuda_graph=False,
                 checkpoints='boundaries' if coupled else False, bake_start=coupled)
    from ars.world.physics.core.particles.seeding import liquid_spacings
    row = coupled_rest(SimpleNamespace(scene=raw, thresholds=limits),
                       {f'run{steps}:{device}': dict(ok=True, artifact=ctx.path)}, {device: steps}, settled_pose=settled_pose,
                       liquids=liquid_spacings(raw.get('particles', [])))
    ctx.write('rest.json', row)
    final = json.loads((ctx.path/'state.json').read_bytes())
    if row['verdict'] == 'n/a':
        raise RuntimeError('Missing coupled rest observations')
    if coupled and not row['reason']:
        from ars.base.records.checkpoint.packaged import copy_settled_store
        raw['initial_checkpoint'] = copy_settled_store(report['checkpoint'], scene.parent)
    elif not row['reason']:
        apply_settled(raw, row['measure']['settled'])
    return row['reason'], _positions(final), row['measure']


def _release_points(row):
    if 'fill' in row:
        fill = row['fill']
        if 'region' in fill:
            return fill['region']
        if 'container' in fill:
            raise ValueError('Set the release height on the particle container.')
        if 'emitter' in fill:
            raise ValueError('Set the release height on the emitter body.')
        row = fill
    if 'start' in row:
        return [row['start'], *row.get('nodes', ())]
    return [row.setdefault('position', [0., 0., 0.])]


def bake(scene, names, commit, *, release_height=None, device=None):
    from ars.world.physics.probes.stability import simulate
    from ars.world.physics.probes.stability_cache import split_poses
    from ars.front.cli.stability_watch import _export
    scene = Path(scene)
    raw = json.loads(scene.read_bytes())
    groups = [raw.get(k, ()) for k in ('objects', 'bodies', 'cloths', 'softs', 'particles', 'rods')]
    groups.append((raw.get('cloth_uipc') or {}).get('cloths', ()))
    targets = {item['name']: item for group in groups for item in group}
    missing = set(names)-targets.keys()
    if missing:
        raise ValueError('Unknown placement targets: '+', '.join(sorted(missing)))
    if release_height is not None:
        for name in names:
            row = targets[name]
            points = _release_points(row)
            dz = release_height - points[0][2]
            if dz:
                raw.pop('initial_checkpoint', None)
                for point in points:
                    point[2] += dz
        scene.write_text(json.dumps(raw))
    limits = json.loads((RUBRIC_DIR/'thresholds.json').read_bytes())
    cache = os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path']/'cache'
    measure, rigid = {}, None
    if not coupled_scene(raw) and raw.get('solver', 'xpbd') == 'mujoco':
        rigid = _export(scene, cache)
        if rigid[3].pop('unrepresented'):  # physics the native model lacks: settle in ARS
            rigid = None
    if rigid is None:
        if device is None:
            if raw.get('initial_checkpoint'):
                device = scene_start_device(scene.parent/raw['initial_checkpoint'])
            else:
                device = 'cuda:0' if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1', None) else 'cpu'
        reason, positions, measure = _rollout(scene, raw, commit, device, limits, cache)
    else:
        model, data, labels, info = rigid
        poses = split_poses(raw)[1]
        positions = {}
        result = simulate(model, data, labels, limits['PHY-02'], limits['PHY-01']['penetration_max_m'],
                          poses=poses, end_positions=positions, drop_names=names, horizon=limits['PHY-02']['rest_s'], **info)
        reason = result['failure']
        if not reason and (fixed := set(names) - positions.keys()):
            raise ValueError('Placement requires a free root: '+', '.join(sorted(fixed)))
        if not reason:
            apply_settled(raw, result['settled'])

    if not reason:
        scene.write_text(json.dumps(raw, indent=2)+'\n')
    return dict(stable=not reason, positions={n: positions[n] for n in names if n in positions},
                **({'reason': reason} if reason else {}), **({'measure': measure} if measure else {}))
