# Copyright 2026 The SuperMimic Authors
# Modifications copyright 2026 the ARS authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Ported from hybridrobotics/supermimic@5fb9229 src/supermimic/runners/supermimic_runner.py (SuperMimicRunner, Ratio,
# build_world_model, build_actor); see ../NOTICE. Changed: one motion task with the rep_state actor input, ARS
# MotionTrackingEnv instead of mjlab, local JSONL curves and snapshots instead of W&B.
"""SuperMimic's model-based training loop on a motion-tracking environment.

Every control step the deterministic actor acts in all worlds of the physics environment and the transition goes to a
replay buffer; at ``replay_ratio`` the world model trains on replay windows and the actor-critic trains in imagined
rollouts started from replay states. Reset frames come from the return-based sampler.

The environment provides: ``num_worlds``, ``step_dt``, ``decimation``, ``motion`` (MotionSet), ``fk_compiled``, ``reference_bodies(frames)``,
``soft_limits``, ``default_joint_pos``, ``action_scale``, ``spec`` (termination limits), ``max_step_reward()``,
``randomize()`` with ``randomization`` / ``randomization_ranges()``, ``reset()``/``observe()``/``step(action)``,
``full_state()``, ``goal()``, ``time_steps``, ``action``, ``clip_end`` and ``reset_frames``.
"""
import json
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ars.app.learning.init_state.motion_rsi import MotionBins, ReturnSampler, ReturnSamplerCfg
from ars.app.learning.mbrl.actor import Actor, build_mlp
from ars.app.learning.mbrl.learners import PolicyCfg, PolicyLearner, WorldModelCfg, WorldModelLearner
from ars.app.learning.mbrl.representation import GenCoord
from ars.app.learning.mbrl.world_model import Dynamics, ReplayBuffer, WorldModelEnv, context_scale


@dataclass
class RunnerCfg:
    buffer_size: int = 1000
    replay_ratio: int = 16
    termination_softness: float = .05
    dynamics_hidden_dims: tuple = (2048, 2048, 2048)
    actor_hidden_dims: tuple = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple = (256, 128)
    latent_dim: int = 32
    wm: WorldModelCfg = field(default_factory=WorldModelCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)
    sampling: str = 'return'  # 'return' or 'uniform'
    log_every: int = 100  # control steps between curve lines
    snapshot_s: float = 300.  # wall seconds between actor snapshots
    compile: bool = True


class Ratio:
    """How many updates to run at env step ``step`` for ``ratio`` updates per step (first step: one)."""

    def __init__(self, ratio):
        self.ratio, self.prev = ratio, None

    def __call__(self, step):
        if self.ratio == 0:
            return 0
        if self.ratio < 0 or self.prev is None:
            self.prev = step if self.prev is None else self.prev
            return 1
        repeats = int((step - self.prev) * self.ratio)
        self.prev += repeats / self.ratio
        return repeats


class Runner:
    def __init__(self, env, cfg, out, device, started=None):
        self.env, self.cfg, self.out, self.device = env, cfg, Path(out), device
        self.started = time.time() if started is None else started
        self.out.mkdir(parents=True, exist_ok=True)
        j = len(env.default_joint_pos)
        self.representation = GenCoord(j, env.step_dt, env.decimation, env.fk_compiled, env.soft_limits, env.default_joint_pos)
        env.randomize()
        mean, scale = context_scale(env.randomization_ranges())
        self.context_mean, self.context_scale = mean.to(device), scale.to(device)
        context_dim = len(mean)
        self.dynamics = Dynamics(self.representation, j, context_dim, env.action_scale, env.default_joint_pos,
                                 cfg.dynamics_hidden_dims).to(device)
        goal_dim = env.motion.goal(env.time_steps[:1], torch.zeros(1, 3, device=device),
                                   torch.tensor([[1., 0, 0, 0]], device=device))
        actor_goal_dim, full_goal_dim = goal_dim[0].shape[-1] + goal_dim[2].shape[-1], sum(g.shape[-1] for g in goal_dim)
        self.actor_config = dict(obs_dim=self.representation.rep_state_dim, goal_dims={'motion': actor_goal_dim},
                                 action_dim=j, latent_dim=cfg.latent_dim, hidden_dims=list(cfg.actor_hidden_dims),
                                 history_length=1)
        self.actor = Actor(self.representation.rep_state_dim, {'motion': actor_goal_dim}, j, latent_dim=cfg.latent_dim,
                           hidden_dims=tuple(cfg.actor_hidden_dims)).to(device)
        critic = build_mlp(self.representation.rep_state_dim + full_goal_dim + context_dim, cfg.critic_hidden_dims,
                           1).to(device)
        s = env.spec
        self.wm_env = WorldModelEnv(self.dynamics, env.motion, env.reference_bodies, max_step_reward=env.max_step_reward(),
                                    height_limit=s.anchor_height_limit, gravity_limit=s.anchor_gravity_limit,
                                    softness=cfg.termination_softness)
        self.wm_learner = WorldModelLearner(self.dynamics, cfg.wm, device, compile=cfg.compile)
        self.policy_learner = PolicyLearner(self.actor, critic, self.wm_env, cfg.policy, device, compile=cfg.compile)
        self.buffer = ReplayBuffer(dict(state=(self.representation.full_state_dim, torch.float32),
                                        action=(j, torch.float32), prev_action=(j, torch.float32),
                                        motion_time=(0, torch.long), terminated=(0, torch.bool),
                                        truncated=(0, torch.bool), context=(context_dim, torch.float32)),
                                   cfg.buffer_size, env.num_worlds, device)
        self.bins = MotionBins(env.motion.frames, env.step_dt, device, env.generator)
        self.sampler = None
        if cfg.sampling == 'return':
            self.sampler = ReturnSampler(cfg.sampler, self.bins, env.num_worlds, env.max_step_reward())
            env.reset_frames = self.bins.draw
        elif cfg.sampling != 'uniform':
            raise ValueError(f'unknown sampling {cfg.sampling!r}')

    def context(self):
        r = self.env.randomization
        raw = torch.cat([r['foot_friction'], r['base_com'], r['encoder_bias']], -1)
        return (raw - self.context_mean) / self.context_scale

    @torch.no_grad()
    def collect(self):
        env, rep_of = self.env, self.representation
        state = env.full_state()
        motion_times = env.time_steps.clone()
        rep = rep_of.represent(state)
        content, _, rel_ori = env.goal()
        goal = torch.cat([content, rel_ori], -1)
        context = self.context()
        action = self.actor(rep[:, None], goal)
        prev_action = env.action.clone()
        reward, fell, truncated = env.step(action)
        terminated = fell & ~truncated
        self.buffer.insert(dict(state=state, action=action, prev_action=prev_action, motion_time=motion_times,
                                terminated=terminated, truncated=truncated, context=context))
        self.wm_learner.update_normalization(state, action)
        self.actor.obs_normalizer.update(rep)
        self.actor.goal_normalizers['motion'].update(goal)
        if self.sampler is not None:
            clip_end = env.clip_end
            self.sampler.record(motion_times, reward, terminated, clip_end, truncated & ~clip_end)
        done = fell | truncated
        self.episode_return += reward
        self.episode_length += 1
        self.done_return += torch.where(done, self.episode_return, 0.).sum()
        self.done_length += torch.where(done, self.episode_length, 0).sum()
        self.done_count += done.sum()
        self.fell_count += terminated.sum()
        self.episode_return = torch.where(done, 0., self.episode_return)
        self.episode_length = torch.where(done, 0, self.episode_length)

    def snapshot(self, name):
        path = self.out / 'snap' / name
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=self.actor.state_dict(), config=self.actor_config), path / 'actor.pt')
        torch.save(dict(dynamics=self.dynamics.state_dict(), critic=self.policy_learner.critic.state_dict()),
                   path / 'world_model.pt')
        (path / 'DONE').write_text('')

    def run(self, max_steps=None, max_seconds=None):
        cfg, env, w = self.cfg, self.env, self.env.num_worlds
        stop = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.append(True))
        (self.out / 'runner.json').write_text(json.dumps(asdict(cfg), indent=1, default=str))
        env.reset()
        env.observe()
        zero = torch.zeros((), device=self.device)
        self.episode_return, self.episode_length = torch.zeros(w, device=self.device), torch.zeros(w, dtype=torch.long, device=self.device)
        self.done_return, self.done_length, self.done_count, self.fell_count = zero.clone(), zero.clone(), zero.clone(), zero.clone()
        should_train = Ratio(w / cfg.wm.num_batches / cfg.wm.batch_size / cfg.wm.horizon * cfg.replay_ratio)
        logs, times = {}, dict(collect=0., wm=0., policy=0.)
        next_snapshot, step, mark = cfg.snapshot_s, 0, time.time()
        with (self.out / 'curves.jsonl').open('a') as curves:
            while not stop:
                t = time.time()
                self.collect()
                torch.cuda.synchronize()
                times['collect'] += time.time() - t
                for _ in range(should_train(step)):
                    if self.buffer.count < cfg.wm.horizon:
                        continue
                    t = time.time()
                    logs.update(self.wm_learner.update([self.buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
                                                        for _ in range(cfg.wm.num_batches)]))
                    times['wm'] += time.time() - t
                    t = time.time()
                    starts = []
                    for _ in range(cfg.policy.num_batches):
                        s = self.buffer.sample(1, cfg.policy.batch_size)
                        starts.append({k: s[k][:, 0] for k in ('state', 'prev_action', 'context', 'motion_time')})
                    logs.update(self.policy_learner.update(starts))
                    times['policy'] += time.time() - t
                step += 1
                elapsed = time.time() - self.started
                if step % cfg.log_every == 0:
                    n = max(int(self.done_count), 1)
                    line = dict(step=step, elapsed_s=elapsed, env_steps=step * w,
                                episode_return=float(self.done_return) / n, episode_length=float(self.done_length) / n,
                                episodes=int(self.done_count), fell=int(self.fell_count),
                                steps_per_s=cfg.log_every * w / (time.time() - mark),
                                **{f'{k}_s': v for k, v in times.items()},
                                **{k: float(v) for k, v in logs.items() if v is not None})
                    if self.sampler is not None:
                        line['sampler'] = self.sampler.stats()
                    curves.write(json.dumps(line) + '\n')
                    curves.flush()
                    for k in ('done_return', 'done_length', 'done_count', 'fell_count'):
                        getattr(self, k).zero_()
                    times = dict.fromkeys(times, 0.)
                    mark = time.time()
                if elapsed >= next_snapshot:
                    self.snapshot(str(int(elapsed)))
                    next_snapshot += cfg.snapshot_s
                if (max_steps is not None and step >= max_steps) or (max_seconds is not None and elapsed >= max_seconds):
                    break
        self.snapshot(f'final-{int(time.time() - self.started)}')
        return step
