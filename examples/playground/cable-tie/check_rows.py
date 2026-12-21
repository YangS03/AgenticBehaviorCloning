# SPDX-License-Identifier: Apache-2.0
"""Force every row once through the production environment and a zero-action policy period."""
import argparse
import json
from pathlib import Path

import torch
from backend import make_env
from ars.app.learning.tasks.goal.env import ResetSet


def audit(path, out, worlds):
    selected = ResetSet(path, 'cuda:0')
    cfg = dict(hold_worlds=min(worlds, 8))
    env = make_env(selected, worlds=worlds, device='cuda:0', gamma=.99, config=cfg)
    failures = []
    max_depth = 0.
    counts = dict(rows=len(selected), immediate_success=0, abnormal=0, nonfinite_obs=0, overflow=0)
    try:
        zero = torch.zeros((worlds,env.num_actions),device=env.device)
        for first in range(0,len(selected),worlds):
            width = min(worlds,len(selected)-first)
            ids = first + torch.arange(worlds,device=env.device) % width
            env.sampler.sample = lambda n: ids[:n]
            env.sampler.sample_where = lambda mask: ids
            obs,_ = env.reset()
            good_before = torch.isfinite(obs).all(1)
            _,_,done,extra = env.step(zero)
            fin = torch.isfinite(extra['final_observations']['critic']).all(1) & good_before
            abnormal = done & ~extra['success'] & ~extra['time_outs'].bool()
            overflow = env._overflow != 0
            counts['immediate_success'] += int(extra['success'][:width].sum())
            counts['abnormal'] += int(abnormal[:width].sum())
            counts['nonfinite_obs'] += int((~fin[:width]).sum())
            counts['overflow'] += int(overflow[:width].sum())
            max_depth = max(max_depth,float(env._signals[:width,0].max()))
            for j in torch.where((abnormal | ~fin | overflow)[:width])[0].tolist():
                failures.append(dict(row=first+j, family=selected.manifest['index'][first+j]['family'],
                    depth_m=float(env._signals[j,0]),diverged=bool(extra['diverged'][j]),finite=bool(fin[j]),
                    overflow=int(env._overflow[j])))
        report = dict(reset_sha256=selected.sha256,counts=counts,max_step_depth_m=max_depth,
                      capacity=env.pop_capacity(),failures=failures)
        out.write_text(json.dumps(report,indent=2))
        print(json.dumps(counts),max_depth,flush=True)
        if failures:
            raise ValueError(f'{len(failures)} rows faulted during the first policy period, see {out}')
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--worlds',type=int,default=32)
    a=p.parse_args()
    audit(a.manifest,a.report,a.worlds)
