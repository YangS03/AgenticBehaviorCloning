"""Check every stored stage-one row through the exact training environment before launch."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from ars.app.learning.ppo.runner import rl_task
from ars.app.learning.tasks.goal.env import RLEnv, ResetSet
from backend import task_of
from stage1 import documents, factory


def check(path, worlds):
    task, spec = documents()
    rs = ResetSet(path, 'cuda:0')
    b = factory(worlds=worlds,device='cuda:0')
    env = RLEnv(task_of(task),rl_task(task,spec,rs.sha256),rs,worlds=worlds,device='cuda:0',cache=None,
                gamma=spec['method']['config']['algorithm']['gamma'],backend=b)
    try:
        start_success = env.start_success.nonzero().flatten().tolist()
        rejected = []
        zeros = torch.zeros((worlds,env.num_actions),device=b.device)
        env.pop_capacity()
        for lo in range(0,len(rs),worlds):
            ids=torch.arange(lo,lo+worlds,device=b.device).clamp(max=len(rs)-1)
            env.sampler.sample=lambda n: ids[:n]
            env.sampler.sample_where=lambda mask: ids
            env.reset()
            bad=torch.zeros(worlds,dtype=torch.bool,device=b.device)
            for _ in range(50):
                obs,_,done,extras=env.step(zeros)
                bad |= (done & ~extras['success'] & ~extras['time_outs'].bool()) | extras['diverged'] | ~obs.isfinite().all(1)
            rejected.extend(ids[bad].tolist())
        cap=env.pop_capacity()
        families=Counter(r['family'] for r in rs.manifest['index'])
        return dict(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    states_sha256=rs.manifest['states']['sha256'],families=families,
                    excluded_at_start=start_success,bad_hold_rows=sorted(set(rejected)),capacity=cap)
    finally:
        env.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--worlds',type=int,default=128)
    a=ap.parse_args()
    result=check(a.manifest,a.worlds)
    a.out.write_text(json.dumps(result,indent=1))
    if result['bad_hold_rows'] or any(result['capacity'][k] for k in ('row_overflow_steps','contact_overflow_steps','other_overflow_steps')):
        raise SystemExit('hold preflight failed')
