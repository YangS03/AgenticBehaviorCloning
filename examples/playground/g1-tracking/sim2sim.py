"""Run a SuperMimic G1 tracking actor on ARS physics.

    python sim2sim.py eval   --actor actor.pt --motions '<glob>' --out results.jsonl [--cache DIR]
    python sim2sim.py parity --actor actor.pt --motions '<glob>' --trace trace.pt [--cache DIR]

eval: the paper metric of scripts eval_clips.py on mjlab: each clip plays once from its first frame (joint reset noise
+-0.1 rad, no root noise, no domain randomization); normalized return = reward sum / (clip steps x largest step reward);
a clip fails when the episode terminates before the clip ends.

parity: every step of a trace recorded on mjlab (dump_mjlab_g1.py) becomes one world: the recorded state is written,
the observation, actor output, reward and the next state after the recorded action are compared with the trace.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import torch

from ars.app.learning.mbrl.actor import Actor
from ars.app.learning.mbrl.representation import rep_state, split_full_state
from ars.app.learning.tasks.motion_tracking.env import MotionTrackingEnv, TrackingSpec

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def make_env(a, files, worlds, **spec):
    task = json.loads((HERE / 'tracking.json').read_text())
    return MotionTrackingEnv(REPO / task['pack'], files, TrackingSpec.from_dict({**task['spec'], **spec}),
                             num_worlds=worlds, cache=a.cache, device=a.device, seed=a.seed)


def act(actor, env):
    content, _, rel_ori = env.goal()
    return actor(rep_state(env.full_state())[:, None], torch.cat([content, rel_ori], -1))


def parity(a, files):
    trace = torch.load(a.trace, map_location=a.device, weights_only=True)
    clips = trace['clips']
    files = [f for f in files if Path(f).stem in clips]
    assert [Path(f).stem for f in files] == clips, 'trace clips must be in motion-set order'
    full, steps = trace['full_state'][:, :-1], trace['time_step'][:, :-1]
    n = full.shape[0] * full.shape[1]
    env = make_env(a, files, n, episode_s=None)
    actor = Actor.load(a.actor, a.device)
    flat = lambda x: x.reshape(n, *x.shape[2:])
    mask = torch.ones(n, dtype=torch.bool, device=a.device)
    root_pos, root_quat, qj, lin, ang, vj = split_full_state(flat(full))
    env.write_state(mask, root_pos, root_quat, qj, lin, ang, vj)
    env.time_steps = flat(steps)
    env.read_state()
    env._reference()
    out = {}
    with torch.inference_mode():
        state = env.full_state()
        out['full_state_written'] = (state - flat(full)).abs().amax().item()
        out['rep_state'] = (rep_state(state) - flat(trace['rep_state'][:, :-1])).abs().amax().item()
        content, _, rel_ori = env.goal()
        out['actor_goal'] = (torch.cat([content, rel_ori], -1) - flat(trace['actor_goal'][:, :-1])).abs().amax().item()
        action = act(actor, env)
        out['action_from_ars_obs'] = (action - flat(trace['action'][:, :-1])).abs().amax().item()
        recorded = flat(trace['action'][:, :-1])
        env.action = flat(torch.cat([torch.zeros_like(trace['action'][:, :1]), trace['action'][:, :-2]], 1))
        reward, terminated, truncated = env.step(recorded)
        r_err = reward - flat(trace['reward'][:, :-1])
        out['reward_abs_err'] = dict(max=r_err.abs().amax().item(), mean=r_err.abs().mean().item(),
                                     ref_mean=trace['reward'].mean().item())
        out['terminated'] = int(terminated.sum())
        diff = (env.full_state() - flat(trace['full_state'][:, 1:]))[~terminated]
        names = ('root_pos', 'root_quat', 'joint_pos', 'root_lin_vel', 'root_ang_vel', 'joint_vel')
        out['next_state_abs_err'] = {k: dict(max=d.abs().amax().item(), mean=d.abs().mean().item())
                                     for k, d in zip(names, split_full_state(diff))}
        if a.verbose:
            k = full.shape[1]
            jv = split_full_state(env.full_state() - flat(trace['full_state'][:, 1:]))[5].abs().amax(-1)
            for label, err in (('reward', r_err.abs()), ('joint_vel', jv)):
                top = err.topk(8).indices.tolist()
                out['worst_' + label] = [(i // k, i % k, round(err[i].item(), 4), round(r_err[i].item(), 4)) for i in top]
            print(sorted(((i // k, i % k) for i in (r_err.abs() > 0.01).nonzero()[:, 0].tolist())))
    print(json.dumps(out, indent=1))


def evaluate(a, files):
    env = make_env(a, files, len(files), episode_s=None, pose_noise=[0.] * 6, velocity_noise=[0.] * 6)
    actor = Actor.load(a.actor, a.device)
    mo, n = env.motion, len(files)
    clip_steps = (mo.ends - mo.starts - 2).float()
    max_step = env.max_step_reward()
    t0 = time.time()
    with torch.inference_mode():
        env.reset(frames=mo.starts.clone())
        env.observe()
        done = torch.zeros(n, dtype=torch.bool, device=a.device)
        fell, ret, steps = torch.zeros_like(done), torch.zeros(n, device=a.device), torch.zeros(n, device=a.device)
        mpkpe, rel, jerr = (torch.zeros(n, device=a.device) for _ in range(3))
        while not done.all():
            live = ~done
            mpkpe += live * (env.ref[0] - env.bodies[0]).norm(dim=-1).mean(-1)
            rel += live * (env.relative_pos - env.bodies[0]).norm(dim=-1).mean(-1)
            jerr += live * (mo.joint_pos[env.time_steps] - env.state['joint_pos']).norm(dim=-1)
            reward, terminated, truncated = env.step(act(actor, env))
            ret += live * reward
            steps += live
            fell |= live & terminated
            done |= terminated | truncated
    norm = (ret / (clip_steps * max_step)).clamp(max=1.0)
    rec = {'actor': str(a.actor), 'physics': 'ars', 'eval_s': round(time.time() - t0, 1), 'clips': n,
           'normalized_return_mean': norm.mean().item(), 'failures': int(fell.sum()),
           'mpkpe_m': (mpkpe / steps).mean().item(), 'body_pos_rel_m': (rel / steps).mean().item(),
           'joint_pos_err_rad': (jerr / steps).mean().item(),
           'per_clip': {name: [round(norm[i].item(), 4), bool(fell[i]), int(steps[i])] for i, name in enumerate(mo.names)}}
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print({k: v for k, v in rec.items() if k != 'per_clip'}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('eval', 'parity'))
    p.add_argument('--actor', required=True)
    p.add_argument('--motions', required=True)
    p.add_argument('--trace')
    p.add_argument('--out')
    p.add_argument('--cache', default=str(HERE / '.cache'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args()
    files = sorted(glob.glob(a.motions))
    (parity if a.mode == 'parity' else evaluate)(a, files)


if __name__ == '__main__':
    main()
