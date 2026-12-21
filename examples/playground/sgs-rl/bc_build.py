"""BC dataset from control-stack expert recordings, without replay and without action inversion:
the recorded joint_target stream downsampled to the policy period gives the labels, the training env gives the
observations of the recorded states.

    python bc_build.py <task.json> <reset_set.json> <cache> --spec <rl-spec.json> \
        --out <dataset.npz> <trajectory.json ...> [--device cuda:0] [--chunk 512]

Recordings: ars.trajectory.v1 whose samples carry `joint_target`, `joint_target_channels` and `control_state`
(sgs-yam/yam.py Expert.stamp: the stack's command for the control step that starts at the sample), one sample per
control step, successes only. The spec's action must be a joint mode (delta or absolute) at the speed fraction the
expert ran at (the scene robot entry), so labels need no inversion of anything but the linear action map.

Policy step k starts at sample P k (P = decimation control steps). The reset restores that sample's setpoint ramp
(control_state: the reset set's init_state.control_state arrays, tasks.goal.env.RLEnv._resume_ramps), whose waypoint
is joint_target[P k] (the recorded control_state.goal equals the sample's joint_target). The policy's waypoint is the
expert's command at the start of the next period, joint_target[P (k + 1)], which is the next reset row's restored
waypoint, so the label chain and the resets agree. Arm label (delta) = (joint_target[P (k + 1)] - joint_target[P k]) /
(speed limit x policy period) (world.physics.control.actions.from_joint_target). The gripper is a joint_target delta too
(RL-SETTINGS 1), one action for all its actuators, scale = gripper speed limit x policy period; its reset holds the
restored input (no ramp: the expert sets its gripper command in one jump that the stack ramps over many periods), so
the label follows that ramp: the policy's gripper waypoint w_k = w_{k-1} + scale x a_k with a_k =
clamp((joint_target[P (k + 1)] - w_{k-1}) / scale, -1, 1), w_{-1} = control_state[0].q. |a| <= 1 holds when the expert never commands faster than the limit; the report gives max |a| per channel
and the pairs over 1 (clipped to 1 in the dataset). Observation = the env's actor / critic observation of the recorded
state (reset as a dynamic row with its ramp) with prev_action = the previous label (k = 0: the env's reset value). With an
init_state.fixed_body_pose spec the rows reset at the nominal board pose (offset 0: fixed_body.pose as the expert saw it).

Writes <out> (bc.save_dataset: obs, critic_obs, actions, world, step, frame, trajectory, outcome, ended_at, meta) and
<out>.json (per trajectory: policy steps, max |a| per channel, pairs over 1, per tau group the expert policy steps left).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ars.app.learning.init_state import trajectories as T
from ars.app.learning.ppo import bc
from ars.app.learning.ppo import runner as _ppo
from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
from ars.base.contracts.learning.reset_set import state_row
from ars.base.contracts.validate import read_json
from ars.base.tasks.definition import load_task


GROUPS = 20


def recording(path):
    """(samples, header): the samples of a successful stack recording, cut at the success step."""
    header = json.loads(Path(path).read_text())
    if header['outcome']['state'] != 'succeeded':
        raise SystemExit(f'{path}: not a success')
    samples, _ = T.load(path)
    if 'joint_target' not in samples[0]['state']:
        raise SystemExit(f'{path}: no joint_target stream (record with the control-stack expert)')
    return samples, header


def labels(env, samples, P):
    """(actions (K, num_actions), start samples (K,)) of one recording: one pair per whole policy period."""
    from ars.world.physics.control.actions import from_joint_target
    names = samples[0]['state']['joint_target_channels']
    if list(names) != list(env.setpoints.names):
        raise SystemExit(f'recorded channels {names} differ from the env {list(env.setpoints.names)}')
    jt = torch.tensor([s['state']['joint_target'] for s in samples], dtype=torch.float64)
    K = (len(samples) - 1) // P
    start = np.arange(K) * P
    previous, target = jt[start], jt[start + P]
    arm = env.arm_ch.cpu()
    if env.joint_mode == 'delta':
        a = from_joint_target('delta', target[:, arm], previous=previous[:, arm], scale=env.joint_step.cpu().double())
    elif env.joint_mode == 'absolute':
        raise SystemExit('absolute arm labels need q_ref per episode start; use a delta spec')
    else:
        raise SystemExit(f'joint mode {env.joint_mode!r}: exact labels need a joint action mode')
    if len(env.grip):
        ch = env.grip_ch.cpu()
        scale = env.grip_step.cpu().double()
        w = torch.tensor(samples[0]['state']['control_state']['q'], dtype=torch.float64)[ch]
        grip = torch.empty(K, dtype=torch.float64)
        for k in range(K):   # the policy's own waypoint chain at the gripper speed limit
            grip[k] = ((target[k, ch] - w) / scale).mean().clamp(-1., 1.)
            w = w + scale * grip[k]
        a = torch.cat((a, grip[:, None]), 1)
    return a.float().numpy(), start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', type=Path)
    ap.add_argument('reset_set', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('trajectories', type=Path, nargs='+')
    ap.add_argument('--spec', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    started = time.time()
    task = load_task(args.task)
    rs = ResetSet(args.reset_set, args.device)
    spec = read_json(args.spec)
    rl = _ppo.rl_task(json.loads(args.task.read_text()), spec, rs.sha256)
    cfg = _ppo._merge(_ppo.DEFAULT_PPO, rl['method']['config'])
    scene = json.loads((args.task.parent / json.loads(args.task.read_text())['scene']).read_text())
    robot = next(r for r in scene['robots'] if r['name'] == rl['task']['action']['robot'])
    spec_fraction = rl['task']['action']['joint'].get('speed_fraction')
    if robot.get('speed_fraction') != spec_fraction:
        raise SystemExit(f'scene speed_fraction {robot.get("speed_fraction")} != spec {spec_fraction}: the expert and the policy must share it')
    W = args.chunk
    env = RLEnv(task, rl, rs, worlds=W, device=args.device, cache=str(args.cache), gamma=cfg['algorithm']['gamma'], seed=0,
                use_cuda_graph=False)
    P, dt = env.decimation, 1. / env.control_hz
    dev = env.device
    world = torch.arange(W, device=dev)
    env.sampler.sample = lambda n: world[:n]
    env.sampler.sample_where = lambda mask: world
    env.sampler.record_where = lambda *a, **k: None
    rs.columns = {c: v.clone() for c, v in rs.columns.items()}
    rs.dynamic = rs.dynamic.clone()
    rs.dynamic[:W] = True
    if env.fixed_pose is not None:   # the expert ran at the nominal board pose: rows at offset 0, no draw, no carry
        rs.fixed_body_offset = torch.zeros((len(rs), env.fixed_pose.low.shape[0], 3), device=dev)
    width = {c: v.shape[1:] for c, v in rs.columns.items()}
    if env.control is None:
        raise SystemExit('the reset set has no control_state (python -m ars.app.learning.init_state.control_state): '
                         'the labels start from the restored setpoint ramp')
    from ars.app.learning.init_state.control_state import FIELDS
    ramps, own = env.control
    ramps = ramps.clone()
    env.control = ramps, own
    out = {k: [] for k in ('obs', 'critic_obs', 'actions', 'world', 'step', 'frame')}
    per = []
    for t, path in enumerate(args.trajectories):
        samples, header = recording(path)
        times = np.array([s['t_s'] for s in samples])
        if not np.allclose(np.diff(times), dt, atol=1e-6):
            raise SystemExit(f'{path}: samples are not one per control step')
        success_step = header['outcome']['step']
        act, start = labels(env, samples, P)
        over = np.abs(act) > 1 + 1e-5
        clipped = np.clip(act, -1., 1.)
        prev = np.vstack([np.zeros((1, act.shape[1]), np.float32), clipped[:-1]])
        rows = np.asarray([state_row(samples[i]['state'], rs.layout) for i in start], np.float32)
        recorded = torch.tensor([[samples[i]['state']['control_state'][f] for f in FIELDS] for i in start],
                                dtype=torch.float32, device=dev).transpose(1, 2)[:, own]   # (K, channels, FIELDS)
        obs, critic = [], []
        for s in range(0, len(start), W):
            block = rows[s:s + W]
            n = len(block)
            block = np.concatenate([block, np.repeat(block[-1:], W - n, 0)])
            for c, v in bc.split_columns(block, rs.layout, dev).items():
                rs.columns[c][:W] = v.reshape(W, *width[c])
            ramps[:W] = torch.cat([recorded[s:s + W], recorded[s + n - 1:s + n].expand(W - n, -1, -1)])
            env.reset()
            hold = env.prev_action.clone()
            p = torch.as_tensor(np.concatenate([prev[s:s + W], np.zeros((W - n, act.shape[1]), np.float32)]), device=dev)
            if s == 0:
                p[0] = hold[0]       # k = 0: the env's own reset action (0: hold)
            env.prev_action.copy_(p)
            o, c = env._observe(env.execution.observe_tensors())
            obs.append(o[:n].cpu().numpy())
            critic.append(c[:n].cpu().numpy())
        tau = (start + P / 2) * dt / (success_step * dt)
        group = np.minimum((tau * GROUPS).astype(int), GROUPS - 1)
        left = np.ceil((success_step - start) / P).astype(int)      # policy steps to the expert's success
        groups = [dict(group=g, tau=[g / GROUPS, (g + 1) / GROUPS], pairs=int((group == g).sum()),
                       expert_policy_steps_left=int(left[group == g].max()) if (group == g).any() else None) for g in range(GROUPS)]
        per.append(dict(trajectory=str(path), trajectory_id=header['trajectory_id'], samples=len(samples),
                        success_step=success_step, policy_steps=len(start),
                        max_abs_action=np.abs(act).max(0).round(4).tolist(),
                        p99_abs_action=np.quantile(np.abs(act), .99, axis=0).round(4).tolist(),
                        pairs_over_1=int(over.any(1).sum()), entries_over_1=int(over.sum()), groups=groups))
        print('TRAJ ' + json.dumps({k: v for k, v in per[-1].items() if k != 'groups'}), flush=True)
        for k, v in (('obs', np.concatenate(obs)), ('critic_obs', np.concatenate(critic)), ('actions', clipped),
                     ('world', np.full(len(start), t)), ('step', np.arange(len(start))), ('frame', start)):
            out[k].append(v)
    arrays = {k: np.concatenate(v).astype(np.float32 if k in ('obs', 'critic_obs', 'actions') else np.int64) for k, v in out.items()}
    arrays['trajectory'] = arrays['world'].copy()
    arrays['outcome'] = np.zeros(len(per), np.int64)                           # 0 = success (bc.world_kinds)
    arrays['ended_at'] = np.array([p['policy_steps'] for p in per], np.int64)
    arrays['residual'] = np.zeros(len(arrays['actions']), np.float32)
    meta = dict(source='bc_build.py: recorded joint_target at the policy period (no replay, no inversion)',
                spec=str(args.spec), task=str(args.task), reset_set=str(args.reset_set), actor_fields=list(env.actor_fields),
                critic_fields=list(env.critic_fields), num_actions=env.num_actions, joint_mode=env.joint_mode,
                critic_obs_width=int(arrays['critic_obs'].shape[1]), decimation=P, control_hz=env.control_hz,
                speed_fraction=spec_fraction, joint_step=env.joint_step.tolist(),
                grip_step=env.grip_step.tolist() if len(env.grip) else None, max_episode_length=env.max_episode_length,
                trajectories=[p['trajectory_id'] for p in per], pairs=int(len(arrays['actions'])),
                max_abs_label=np.max([p['max_abs_action'] for p in per], 0).tolist(),
                pairs_over_1=int(sum(p['pairs_over_1'] for p in per)),
                wall_s=round(time.time() - started, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bc.save_dataset(args.out, arrays, meta)
    Path(str(args.out) + '.json').write_text(json.dumps(dict(meta, per_trajectory=per), indent=1))
    print('BC ' + json.dumps({k: meta[k] for k in ('pairs', 'num_actions', 'critic_obs_width', 'max_abs_label', 'pairs_over_1', 'wall_s')}), flush=True)
    env.close()


if __name__ == '__main__':
    main()
