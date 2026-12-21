"""Prepare the recorded cable-tie BC pairs for the shared env. Run from this task's directory.

Reuse the recorded FK features (the two sites and tie.state use the same definitions in both envs).
Read q, qd and controls from the expert recordings: RLEnv observes robot coordinates in model order
and velocities in SI units. Recompute delta labels in the current task's policy period.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import backend as tie
from ars.app.learning.init_state.recordings import read
from ars.app.learning.ppo.bc import save_dataset
from ars.world.physics.control.actions import from_joint_target


def prepare(old, out):
    prof = json.loads(tie.PROFILE.read_text())
    task = prof['task']
    with np.load(old) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop('meta')))
    old_fields = ['joints.q', 'joints.qd', 'tcp.pose', 'prev_action', 'tie.state']
    new_fields = ['joints.q', 'joints.qd', 'tie.grasp_sites', 'prev_action', 'tie.state']
    for side in ('actor', 'critic'):
        if meta[f'{side}_fields'] != old_fields or task['observation'][side]['fields'] != new_fields:
            raise ValueError('unexpected observation layout')
    m, _, info, _ = tie.build_model()
    robot_j = [j for j in range(m.njnt) if m.joint(j).name.startswith(('left__', 'right__'))]
    coords, dofs = sorted(m.jnt_qposadr[robot_j]), sorted(m.jnt_dofadr[robot_j])
    period_s = task['decimation'] * m.opt.timestep
    for w, trial in enumerate(meta['trajectories']):
        header, data = read(trial['trajectory'], ('joint_q','joint_qd','control_state','joint_target'))
        if header['trajectory_id'] != trial['trajectory_id'] or header['outcome']['state'] != 'succeeded':
            raise ValueError(f"unexpected trajectory {trial['trajectory']}")
        period = round(period_s / header['control_dt_s'])
        if not np.isclose(period * header['control_dt_s'], period_s):
            raise ValueError('policy period is not an integer number of samples')
        mask = arrays['world'] == w
        frames = arrays['frame'][mask]
        np.testing.assert_array_equal(frames, period * np.arange(mask.sum()))
        scale = np.asarray(header['source']['control']['speed']) * period_s
        np.testing.assert_allclose(scale, meta['scale'], rtol=1e-4, atol=1e-6)
        label = from_joint_target('delta', torch.as_tensor(data['joint_target'][frames+period-1], dtype=torch.float64),
                                  previous=torch.as_tensor(data['control_state'][frames,1], dtype=torch.float64),
                                  scale=torch.as_tensor(scale, dtype=torch.float64)).numpy().clip(-1,1)
        np.testing.assert_allclose(label, arrays['actions'][mask], atol=1e-4, rtol=1e-4)
        arrays['actions'][mask] = label
        for key in ('obs', 'critic_obs'):
            a = arrays[key]
            a[mask, :len(coords)] = data['joint_q'][frames][:, coords]
            a[mask, len(coords):len(coords)+len(dofs)] = data['joint_qd'][frames][:, dofs]
            start = len(coords)+len(dofs)+18
            a[mask, start:start+label.shape[1]] = np.vstack([np.zeros_like(label[0]), label[:-1]])
    if not all(np.isfinite(arrays[k]).all() for k in ('obs','critic_obs','actions')):
        raise ValueError('nonfinite BC values')
    meta.update(actor_fields=new_fields, critic_fields=new_fields, spec=str(tie.PROFILE.name),
                source='recorded q/qd and waypoints in shared RLEnv order, original recorded site and tie FK features',
                source_sha256=hashlib.sha256(Path(old).read_bytes()).hexdigest(),
                max_episode_length=int(np.ceil(task['horizon_steps']/task['decimation'])))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(out, arrays, meta)
    out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(f"{meta['pairs']} pairs, {arrays['obs'].shape[1]} observations, {arrays['actions'].shape[1]} actions")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('old', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    prepare(a.old, a.out)
