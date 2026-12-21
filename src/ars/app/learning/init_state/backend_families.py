# SPDX-License-Identifier: Apache-2.0
"""Generate OmniReset families on one task backend using its complete reset-set rows as source states."""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import omnireset
from ars.app.learning.init_state.journal import write_npz
from ars.app.learning.init_state.reset_sets import FAMILIES, PENETRATION_M, SETTLE_STEPS, Rejected, family_params
from ars.base.contracts.learning.reset_set import validate_reset_set
from ars.base.contracts.robots.acceptance import REST_DEG, REST_M


def _sources(world, name, params, manifest, data, source_ids):
    # Family requests may use different width, friction, COM and approach constraints.
    world.__dict__.pop('_omnireset_grasps', None)
    if name not in ('goal_dislodge', 'held_carry'):
        omnireset.FAMILIES[name].sources(world, params, 1, 1, None)
        return
    if name == 'goal_dislodge':
        world.gripper_facts()
        for body in world.objects:
            omnireset._body_grasps(world, body, params)
    else:
        omnireset.check_held_carry(params, recorded_rows=True)
    states, last_times = [], {}
    wanted = set(params['trajectories'])
    for i in source_ids:
        if manifest['index'][i]['family'] != 'trajectory':
            continue
        prov = manifest['index'][i]['provenance']
        if wanted and prov.get('trajectory') not in wanted and prov.get('trajectory_id') not in wanted:
            continue
        trajectory, time = prov.get('trajectory_id'), prov.get('t_s')
        if name == 'held_carry' and time is not None:
            if time < last_times.get(trajectory, -np.inf) + params['stride_s'] - 1e-9:
                continue
            last_times[trajectory] = time
        row = {k: data[k][i] for k in world.b.columns}
        if 'control_state' in data:
            row['control_state'] = data['control_state'][i]
        world.activate(row)
        if name == 'goal_dislodge' and not world.success():
            continue
        held = world.held(world.objects) if name == 'held_carry' else []
        if name == 'held_carry' and not held:
            continue
        poses = world.body_q()
        states.append(dict(row=row, state=dict(body_q=poses), poses=poses, held=held, tcp=world.tcp_pose(),
                           supports={}, t_s=prov.get('t_s'), provenance=dict(source=name, source_row=i,
                           source_trajectory_id=prov.get('trajectory_id'), source_t_s=prov.get('t_s'))))
    if not states:
        raise ValueError(f'{name}: none of the {len(source_ids)} selected backend rows satisfies its source predicate')
    if name == 'goal_dislodge':
        grouped = defaultdict(list)
        for state in states:
            grouped[state['provenance']['source_trajectory_id']].append(state)
        selected = []
        for group in grouped.values():
            take = min(len(group), params['goal_samples'])
            selected.extend(group[i] for i in np.linspace(0, len(group)-1, take).round().astype(int))
        world._omnireset_goals = SimpleNamespace(states=selected)
    else:
        world._held_carry = SimpleNamespace(states=states)


def _attempt(world, family, params, rng, settle):
    world.activate(world.base)
    world.source_poses = world.body_q()
    q, ctrl, info = family.candidate(world, params, rng, None)
    world.write(q, ctrl)
    if world.penetration() > PENETRATION_M:
        raise Rejected('penetration')
    measures = family.generate(world, params, info)
    family.check(world, params, info)
    for body in world.objects:
        if not world.supported(body) and body not in world.held([body]):
            raise Rejected('unsupported')
    if world.success():
        raise Rejected('goal_satisfied')
    # Validate the exact candidate from rest, including its task-specific extras, then save the tested initial state.
    row = world.b.reset_row()
    world.source = row
    world.write(row['joint_q'], row['ctrl'])
    row = world.b.reset_row()
    if any(not np.isfinite(v).all() for v in row.values()):
        raise Rejected('nonfinite')
    if world.penetration() > PENETRATION_M:
        raise Rejected('penetration')
    before = world.body_q()
    world.step(settle)
    after = world.body_q()
    if np.linalg.norm(after[:, :3]-before[:, :3], axis=1).max() > REST_M:
        raise Rejected('settle')
    turn = Rotation.from_quat(after[:, 3:]) * Rotation.from_quat(before[:, 3:]).inv()
    if np.degrees(turn.magnitude()).max() > REST_DEG:
        raise Rejected('settle')
    family.check(world, params, info)
    for body in world.objects:
        if not world.supported(body) and body not in world.held([body]):
            raise Rejected('unsupported')
    if world.success():
        raise Rejected('goal_satisfied')
    return row, dict(info.get('perturbation', {}), **measures)


def build(backend, source_manifest, out, families, *, arm, objects, approach, pad_geoms,
          seed=0, base_row=0, tcp_offset_m=None, attempts=10, settle_steps=SETTLE_STEPS, source_ids=None):
    """Write a generated-only v4 reset set. source_ids selects records for held/goal qualification.
    Raises when a requested quota is not reached; build_report.json records per-family rejection counts.
    """
    source_manifest, out = Path(source_manifest), Path(out)
    manifest = validate_reset_set(json.loads(source_manifest.read_text()))
    states_path = source_manifest.parent / manifest['states']['path']
    if hashlib.sha256(states_path.read_bytes()).hexdigest() != manifest['states']['sha256']:
        raise ValueError('source reset-set checksum differs from its manifest')
    if backend.layout().to_dict() != manifest['layout']:
        raise ValueError('source reset-set layout differs from the build world')
    if not families or set(families) - set(omnireset.FAMILIES):
        raise ValueError('expected one or more named OmniReset families')
    if any(type(v) is not int or v < 1 for v in (attempts, settle_steps)):
        raise ValueError('attempts and settle_steps must be positive integers')
    out.mkdir(parents=True, exist_ok=False)
    rows, index, declared, rejected = [], [], {}, {}
    # npz members are compressed/read as whole arrays on access: load each needed column only once.
    with np.load(source_manifest.parent / manifest['states']['path']) as archive:
        data = {k: archive[k] for k in (*backend.columns, 'control_state', 'control_channels') if k in archive}
    from ars.app.learning.init_state.mujoco_reset_world import MujocoFamilyWorld
    base = {k: v[base_row] for k, v in data.items() if k != 'control_channels'}
    world = MujocoFamilyWorld(backend, arm=arm, objects=objects, approach=approach, pad_geoms=pad_geoms,
                              base=base, seed=seed, tcp_offset_m=tcp_offset_m)
    if 'control_channels' in data and list(data['control_channels']) != world.names:
        raise ValueError('source control channel order differs from the build world')
    ids = list(range(len(manifest['index']))) if source_ids is None else list(source_ids)
    for name, request in families.items():
        cfg = dict(request)
        count = cfg.pop('count')
        if type(count) is not int or count < 1:
            raise ValueError(f'{name}.count must be a positive integer')
        params = family_params(name, cfg)
        reasons = Counter()
        done = 0
        try:
            _sources(world, name, params, manifest, data, ids)
            for i in range(count * attempts):
                seed = [world.seed, FAMILIES.index(name), i]
                try:
                    row, record = _attempt(world, omnireset.FAMILIES[name], params, np.random.default_rng(seed), settle_steps)
                except Rejected as exc:
                    reasons[str(exc)] += 1
                    continue
                index.append(dict(id=len(rows), family=name, state='rest', provenance=dict(seed=seed, **record)))
                rows.append(row)
                done += 1
                if done == count:
                    break
        finally:
            rejected[name] = dict(reasons)
            declared[name] = dict(count=done, params=dict(params, requested=count, base_row=base_row,
                                  source_states_sha256=manifest['states']['sha256'], arm=arm, objects=list(objects), tcp_offset_m=world.tcp_offset.tolist()))
            (out/'build_report.json').write_text(json.dumps(dict(families=declared, rejections=rejected), indent=1))
        if done != count:
            raise ValueError(f'{name}: accepted {done}/{count}, rejections {dict(reasons)}')
    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if 'control_state' in arrays:
        arrays['control_channels'] = np.asarray(world.names)
    sha = write_npz(out/'states.npz', arrays)
    result = validate_reset_set(dict(manifest, seed=world.seed, index=index, families=declared, rejections=rejected,
                         states=dict(path='states.npz', sha256=sha, count=len(rows)),
                         validation=dict(max_initial_penetration_m=PENETRATION_M, settle_steps=settle_steps, finite=True)))
    (out/'reset_set.json').write_text(json.dumps(result, indent=1))
    return result
