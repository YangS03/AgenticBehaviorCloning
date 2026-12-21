"""Re-observe the stage-one demonstration labels through the exact PPO backend and field order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ars.app.learning.init_state.recordings import read_columns
from ars.app.learning.ppo import bc, runner
from ars.app.learning.tasks.goal.env import RLEnv, ResetSet
from ars.world.physics.control.actions import from_joint_target
from backend import LOGIC, task_of
from stage1 import DATA, SOURCE, documents, factory


def build(out, worlds):
    source = DATA/'derived/bc-s1bit-v2/bc_s1bit.npz'
    with np.load(source) as packed:
        arrays = {k:packed[k] for k in packed.files if k not in ('obs','critic_obs','meta')}
        meta = json.loads(str(packed['meta']))
    if meta['stage'] != 'bit_into_driver':
        raise ValueError('expected bit insertion demonstrations')
    task, spec = documents()
    rs = ResetSet(SOURCE, 'cuda:0')
    b = factory(worlds=worlds, device='cuda:0')
    env = RLEnv(task_of(task), runner.rl_task(task,spec,rs.sha256), rs, worlds=worlds, device='cuda:0',
                cache=None, gamma=spec['method']['config']['algorithm']['gamma'], backend=b)
    try:
        scale = env.joint_step.cpu().double()
        np.testing.assert_allclose(scale.numpy(),meta['scale'],rtol=1e-4,atol=1e-6)
        for key in ('obs','critic_obs'):
            arrays[key] = np.empty((len(arrays['actions']),env.num_obs if key=='obs' else env.num_privileged_obs),np.float32)
        for wi, demo in enumerate(meta['trajectories']):
            td = DATA/'raw'/Path(demo['trajectory']).name
            header = json.loads((td/'trajectory.json').read_text())
            if header['trajectory_id'] != demo['trajectory_id']:
                raise ValueError(f'{td}: trajectory identity changed')
            z = read_columns(td/'samples.npz',('joint_q','joint_qd','ctrl','eq_active','object_states','device_time_s',
                                               'qacc_warmstart','joint_target','control_state'))
            ids = np.flatnonzero(arrays['world']==wi)
            frame = arrays['frame'][ids]
            np.testing.assert_array_equal(frame,np.arange(demo['stage']['start'],demo['stage']['event']))
            labels = from_joint_target('delta',torch.as_tensor(z['joint_target'][frame],dtype=torch.float64),
                                       previous=torch.as_tensor(z['control_state'][frame,1],dtype=torch.float64),scale=scale)
            np.testing.assert_allclose(labels.clamp(-1,1).numpy(),arrays['actions'][ids],atol=1e-4)
            prev = np.vstack((np.zeros((1,env.num_actions)),arrays['actions'][ids[:-1]]))
            for start in range(0,len(ids),worlds):
                sel = slice(start,start+worlds)
                idx = frame[sel]
                cols = {c:z[c][idx] for c in ('joint_q','joint_qd','ctrl','eq_active','qacc_warmstart')}
                cols.update({c:np.asarray([z['object_states'][k][c] for k in idx]) for c in LOGIC})
                cols['time'] = np.asarray(z['device_time_s'])[idx,None]
                b.write_rows({k:torch.as_tensor(v,device=b.device) for k,v in cols.items()},
                             worlds=torch.arange(len(idx),device=b.device))
                env.prev_action[:len(idx)] = torch.as_tensor(prev[sel],device=b.device)
                for k,fields in [('obs',env.actor_fields),('critic_obs',env.critic_fields)]:
                    arrays[k][ids[sel]] = env.observe(fields)[:len(idx)].cpu().numpy()
            print('observed',td.name,len(ids),flush=True)
        if not all(np.isfinite(arrays[k]).all() for k in ('obs','critic_obs','actions')):
            raise ValueError('non-finite BC pairs')
        meta.update(source='Stage-one expert labels verified from raw joint_target and control_state, observations rebuilt on ScrewBackend',
                    actor_fields=list(env.actor_fields),critic_fields=list(env.critic_fields),
                    obs_width=env.num_obs,critic_obs_width=env.num_privileged_obs)
        bc.save_dataset(out,arrays,meta)
    finally:
        env.close()


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--worlds',type=int,default=64)
    args=ap.parse_args()
    build(args.out,args.worlds)
