"""PPO baseline for G1 tracking on ARS physics: rsl_rl's OnPolicyRunner with mjlab's G1 tracking PPO settings.

    python train_ppo.py --motions '<glob>' --out RUN_DIR [--worlds 4096] [--max-seconds 11400]

Observations: the actor sees SuperMimic's actor input plus the last action ([rep_state, motion goal without the
reference position, last action]); the critic adds the reference root position window and the randomised parameters.
These are not BeyondMimic's observation terms. Same environment, reward, terminations, reset noise, domain
randomisation and return-based reset sampling as train_mbrl.py. RUN_DIR gets curves.jsonl and snap/<elapsed s>/policy.pt
every 300 s (evaluated by the eval watcher with ``policy_action``).
"""
import argparse
import glob
import json
import time
from pathlib import Path

STARTED = time.time()

import torch  # noqa: E402
from torch import nn  # noqa: E402

from ars.app.learning.init_state.motion_rsi import MotionBins, ReturnSampler, ReturnSamplerCfg  # noqa: E402
from ars.app.learning.mbrl.representation import rep_state  # noqa: E402
from ars.app.learning.tasks.motion_tracking.env import MotionTrackingEnv, TrackingSpec  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PPO = {'num_steps_per_env': 24, 'save_interval': 1000000, 'empirical_normalization': True, 'logger': 'tensorboard',
       'policy': {'class_name': 'ActorCritic', 'init_noise_std': 1.0, 'noise_std_type': 'scalar',
                  'actor_hidden_dims': [512, 256, 128], 'critic_hidden_dims': [512, 256, 128], 'activation': 'elu'},
       'algorithm': {'class_name': 'PPO', 'value_loss_coef': 1.0, 'use_clipped_value_loss': True, 'clip_param': 0.2,
                     'entropy_coef': 0.005, 'num_learning_epochs': 5, 'num_mini_batches': 4, 'learning_rate': 1e-3,
                     'schedule': 'adaptive', 'gamma': 0.99, 'lam': 0.95, 'desired_kl': 0.01, 'max_grad_norm': 1.0}}


def actor_obs(env):
    content, _, rel_ori = env.goal()
    return torch.cat([rep_state(env.full_state()), content, rel_ori, env.action], -1)


def policy_action(policy, env):
    """Deterministic action of a saved policy.pt (``load_policy``) in ``env``."""
    mean, std, mlp = policy
    return mlp((actor_obs(env) - mean) / (std + 1e-2))


def load_policy(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    dims = data['dims']
    layers, width = [], dims[0]
    for h in dims[1:-1]:
        layers += [nn.Linear(width, h), nn.ELU()]
        width = h
    mlp = nn.Sequential(*layers, nn.Linear(width, dims[-1])).to(device)
    mlp.load_state_dict(data['actor'])
    return data['mean'].to(device), data['std'].to(device), mlp.eval()


class TrackingVecEnv:
    """rsl_rl 2.x VecEnv over MotionTrackingEnv (time-outs = clip end or time limit)."""

    def __init__(self, env, sampler):
        self.env, self.sampler = env, sampler
        self.num_envs, self.num_actions, self.device = env.num_worlds, len(env.joint_names), env.device
        self.max_episode_length = env.max_steps
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cfg = {}
        env.randomize()
        r = env.randomization
        self.context = torch.cat([r['foot_friction'], r['base_com'], r['encoder_bias']], -1)
        env.reset()
        env.observe()
        self.num_obs = actor_obs(env).shape[-1]
        self.ret = torch.zeros(self.num_envs, device=self.device)
        self.stats = dict(returns=[], lengths=[], fell=0, episodes=0)

    def _obs(self):
        obs = actor_obs(self.env)
        _, rel_pos, _ = self.env.goal()
        return obs, {'observations': {'critic': torch.cat([obs, rel_pos, self.context], -1)}}

    def get_observations(self):
        return self._obs()

    def reset(self):
        return self._obs()

    def step(self, action):
        env = self.env
        frames = env.time_steps.clone()
        reward, fell, truncated = env.step(action.clamp(-100, 100))
        terminated = fell & ~truncated
        if self.sampler is not None:
            self.sampler.record(frames, reward, terminated, env.clip_end, truncated & ~env.clip_end)
        done = fell | truncated
        self.ret += reward
        self.episode_length_buf = env.episode_steps.clone()
        if done.any():
            self.stats['returns'].append(self.ret[done].sum().item())
            self.stats['episodes'] += int(done.sum())
            self.stats['fell'] += int(terminated.sum())
        self.ret = torch.where(done, 0., self.ret)
        obs, extras = self._obs()
        extras['time_outs'] = truncated
        return obs, reward, done.long(), extras


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--motions', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--worlds', type=int, default=4096)
    p.add_argument('--max-seconds', type=float, default=None)
    p.add_argument('--iterations', type=int, default=1000000)
    p.add_argument('--sampling', default='return', choices=('return', 'uniform'))
    p.add_argument('--snapshot-s', type=float, default=300.)
    p.add_argument('--cache', default=str(HERE / '.cache'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    from rsl_rl.runners import OnPolicyRunner
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    task = json.loads((HERE / 'tracking.json').read_text())
    env = MotionTrackingEnv(REPO / task['pack'], sorted(glob.glob(a.motions)), TrackingSpec.from_dict(task['spec']),
                            num_worlds=a.worlds, cache=a.cache, device=a.device, seed=a.seed)
    sampler = None
    if a.sampling == 'return':
        bins = MotionBins(env.motion.frames, env.step_dt, a.device, env.generator)
        sampler = ReturnSampler(ReturnSamplerCfg(), bins, a.worlds, env.max_step_reward())
        env.reset_frames = bins.draw
    venv = TrackingVecEnv(env, sampler)
    cfg = json.loads(json.dumps(PPO))
    cfg['seed'] = a.seed
    (out / 'ppo.json').write_text(json.dumps(cfg, indent=1))
    state = dict(next_snapshot=a.snapshot_s, mark=time.time())
    curves = (out / 'curves.jsonl').open('a')

    class Runner(OnPolicyRunner):
        def log(self, locs, width=80, pad=35):
            elapsed = time.time() - STARTED
            st = venv.stats
            line = dict(iteration=locs['it'], elapsed_s=elapsed, env_steps=(locs['it'] + 1) * self.num_steps_per_env * venv.num_envs,
                        episode_return=sum(st['returns']) / max(st['episodes'], 1), episodes=st['episodes'], fell=st['fell'],
                        steps_per_s=self.num_steps_per_env * venv.num_envs / max(locs['collection_time'], 1e-9),
                        collect_s=locs['collection_time'], learn_s=locs['learn_time'],
                        action_std=float(self.alg.policy.action_std.mean()))
            if sampler is not None:
                line['sampler'] = sampler.stats()
            curves.write(json.dumps(line) + '\n')
            curves.flush()
            venv.stats = dict(returns=[], lengths=[], fell=0, episodes=0)
            if elapsed >= state['next_snapshot']:
                self.snapshot(str(int(elapsed)))
                state['next_snapshot'] += a.snapshot_s
            if a.max_seconds is not None and elapsed >= a.max_seconds:
                raise KeyboardInterrupt

        def snapshot(self, name):
            path = out / 'snap' / name
            path.mkdir(parents=True, exist_ok=True)
            mlp = self.alg.policy.actor
            dims = [m.in_features for m in mlp if isinstance(m, nn.Linear)] + [mlp[-1].out_features]
            norm = self.obs_normalizer
            torch.save(dict(actor=mlp.state_dict(), dims=dims, mean=norm._mean.detach().clone(),
                            std=norm._std.detach().clone()), path / 'policy.pt')
            (path / 'DONE').write_text('')

    runner = Runner(venv, cfg, log_dir=str(out / 'rsl_rl'), device=a.device)
    print(f'setup {time.time() - STARTED:.0f} s', flush=True)
    try:
        runner.learn(num_learning_iterations=a.iterations)
    except KeyboardInterrupt:
        pass
    runner.snapshot(f'final-{int(time.time() - STARTED)}')
    print(f'stopped at {time.time() - STARTED:.0f} s', flush=True)


if __name__ == '__main__':
    main()
