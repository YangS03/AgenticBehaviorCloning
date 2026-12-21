"""BC dataset from expert trajectories (ars.app.learning.ppo.bc.collect) in the training env (RLEnv with the
spec's task.statistics):

    python bc_collect.py <task.json> <reset_set.json> <cache> --spec <rl-spec.json> \
        --trajectories <list.json> --out <dataset.npz> [--pose-spec <rl-spec with fixed_body_pose>] \
        [--segments 3] [--replicas 4] [--noise 0.1] [--lead 10] [--tol 0.005] [--gripper-lead 0] [--device cuda:0]

<list.json>: [{"path": <trajectory.json>, "fixed_body_offset": [[dx_m, dy_m, yaw_deg], ...] (optional, one per
fixed_body_pose entry of --pose-spec)}, ...]. Trajectories recorded with the fixed bodies moved (a board pose) need
--pose-spec: its init_state.fixed_body_pose is added to the collection env only (no observation field changes), and each
world gets its trajectory's offset. The replay is progress-gated (see bc.collect): the expert path at the speed the
action space allows; --segments starts extra worlds part-way along each trajectory. --gripper-lead (default 0) gives
the gripper label that many policy steps early.
Writes <out> (obs, critic_obs, actions, trajectory, segment, replica, step, frame, world, residual, outcome, ended_at, meta) and
<out>.json (the collection report).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ars.base.contracts.validate import read_json
from ars.app.learning.ppo import bc
from ars.app.learning.ppo import runner as _ppo
from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
from ars.base.tasks.definition import load_task


ap = argparse.ArgumentParser()
ap.add_argument('task', type=Path)
ap.add_argument('reset_set', type=Path)
ap.add_argument('cache', type=Path)
ap.add_argument('--spec', type=Path, required=True)
ap.add_argument('--trajectories', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--pose-spec', type=Path, default=None)
ap.add_argument('--segments', type=int, default=1)
ap.add_argument('--replicas', type=int, default=1)
ap.add_argument('--noise', type=float, default=0.)
ap.add_argument('--lead', type=int, default=None, help='control steps of expert window per policy step (default: decimation)')
ap.add_argument('--tol', type=float, default=5e-3)
ap.add_argument('--gripper-lead', type=int, default=0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--device', default='cuda:0')
args = ap.parse_args()
torch.manual_seed(args.seed)
task = load_task(args.task)
rs = ResetSet(args.reset_set, args.device)
spec = read_json(args.spec)
if args.pose_spec is not None:
    spec['init_state'] = dict(spec['init_state'], fixed_body_pose=read_json(args.pose_spec)['init_state']['fixed_body_pose'])
rl = _ppo.rl_task(json.loads(args.task.read_text()), spec, rs.sha256)
cfg = _ppo._merge(_ppo.DEFAULT_PPO, rl['method']['config'])
listed = read_json(args.trajectories)
rows, digests, offsets = [], [], []
for item in listed:
    r, digest = bc.trajectory_rows(item['path'], rs.layout)
    rows.append(r)
    digests.append(digest)
    offsets.append([[dx, dy, math.radians(yaw)] for dx, dy, yaw in item.get('fixed_body_offset', [])])
entries = len(rl['init_state'].get('fixed_body_pose') or [])
offsets = np.asarray([o or [[0., 0., 0.]] * entries for o in offsets], np.float32) if entries else None
env = RLEnv(task, rl, rs, worlds=len(rows) * args.segments * args.replicas, device=args.device, cache=str(args.cache),
            gamma=cfg['algorithm']['gamma'], seed=args.seed)
arrays, report = bc.collect(env, rows, offsets=offsets, lead=args.lead, gripper_lead=args.gripper_lead, segments=args.segments,
                            replicas=args.replicas, tol=args.tol,
                            noise=args.noise, seed=args.seed)
per, owner = [], np.arange(len(arrays['outcome'])) // (args.segments * args.replicas)
for k, item in enumerate(listed):
    clean = report['clean_outcomes'][k]
    per.append(dict(path=item['path'], sha256=digests[k], frames=len(rows[k]), clean=clean,
                    pairs=int((arrays['trajectory'] == k).sum()),
                    success_worlds=int((arrays['outcome'][owner == k] == 0).sum())))
report.update(trajectories_detail=per, task=str(args.task), reset_set=str(args.reset_set), reset_set_sha256=rs.sha256,
              spec=str(args.spec), pose_spec=None if args.pose_spec is None else str(args.pose_spec))
meta = dict(actor_fields=list(env.actor_fields), critic_fields=list(env.critic_fields), num_actions=env.num_actions,
            joint_mode=env.joint_mode, critic_obs_width=int(arrays['critic_obs'].shape[1]), decimation=env.decimation,
            control_hz=env.control_hz, max_episode_length=env.max_episode_length, trajectories=[p['sha256'] for p in per])
args.out.parent.mkdir(parents=True, exist_ok=True)
bc.save_dataset(args.out, arrays, meta)
Path(str(args.out) + '.json').write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k not in ('trajectories_detail', 'clean_outcomes')}))
print('clean outcomes:', report['clean_outcomes'])
env.close()
