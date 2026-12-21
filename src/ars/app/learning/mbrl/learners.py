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
# Ported from hybridrobotics/supermimic@5fb9229 src/supermimic/learners/wm_learner.py (WorldModelLearner) and
# learners/policy_learner.py (gae_returns, BpttPolicyLearner, ActorCriticPolicyLearner); see ../NOTICE. Changed: the
# actor-critic learner only, one motion task without the latent behaviour-cloning term.
"""The two learners of SuperMimic's model-based loop: supervised multi-step world-model training on replay windows,
and actor-critic policy training through imagined world-model rollouts (backpropagation through time with a critic
bootstrap and a GAE-fitted critic)."""
from dataclasses import dataclass

import torch

from ars.app.learning.mbrl.optim import CapturedUpdate, build_optimizers, graph_state, optimize_step


@dataclass
class WorldModelCfg:
    lr: float = 2e-4
    num_batches: int = 10
    batch_size: int = 2048
    horizon: int = 8
    # Bryson's rule: each loss group is weighted 1 / nominal_error^2
    nominal_error: tuple = (('root_pos', .01), ('root_ori', .02), ('joint_pos', .1), ('joint_vel', 3.14))


@dataclass
class PolicyCfg:
    lr: float = 2e-4
    num_batches: int = 1
    batch_size: int = 4096
    horizon: int = 32
    gamma: float = .99
    lam: float = .95
    survival_masking: bool = True
    beta2: float = .95  # faster Adam recovery after gradient spikes
    grad_clip_value: float = .1  # per-element gradient clipping


class WorldModelLearner:
    def __init__(self, dynamics, cfg, device, compile=True):
        self.dynamics, self.cfg = dynamics, cfg
        self.representation = dynamics.representation
        self.params = list(dynamics.parameters())
        self.optimizers = build_optimizers([dynamics], cfg.lr, device=device)
        weights = dict(cfg.nominal_error)
        self.weights = {k: 1. / weights[k] ** 2 for k in self.representation.LOSS_GROUPS}
        self._rollout = torch.compile(self._rollout_eager) if compile else self._rollout_eager
        self._losses = torch.compile(self._losses_eager) if compile else self._losses_eager
        self._update = CapturedUpdate(self._update_from, lambda: graph_state([dynamics], self.optimizers))

    @torch.no_grad()
    def update_normalization(self, states, actions):
        """Dynamics normalizers from fresh collected data (actions as raw policy outputs)."""
        self.dynamics.state_normalizer.update(self.representation.represent(states))
        self.dynamics.action_normalizer.update(self.dynamics.proc(actions))

    def update(self, batches):
        """``batches``: list of replay windows (dict state (B, H, S), action (B, H, A), context (B, H, C))."""
        self.dynamics.train()
        self.dynamics.requires_grad_(True)
        return self._update({k: torch.stack([b[k] for b in batches]) for k in ('state', 'action', 'context')})

    def _update_from(self, batches):
        stats = []
        rep_of = self.representation
        for i in range(batches['state'].shape[0]):
            states, actions = batches['state'][i], batches['action'][i]
            reps, auxes = rep_of.represent(states), rep_of.aux_state(states)
            pred_rep, pred_aux = self._rollout(reps[:, 0], actions, auxes[:, 0], batches['context'][i][:, 0])
            loss, group = self._losses(pred_rep, pred_aux, reps[:, 1:], auxes[:, 1:])
            optimize_step(self.optimizers, loss, self.params, max_norm=1.)
            stats.append(torch.cat([loss[None], group]).detach())
        means = torch.stack(stats).mean(0)
        return {f'wm/{k}': m for k, m in zip(('loss', *self.weights), means)}

    def _rollout_eager(self, rep, actions, aux, context):
        """Autoregressive rollout over the window's actions; the last action's prediction is never scored."""
        reps, auxes = [], []
        for k in range(actions.shape[1] - 1):
            aux, rep = self.dynamics(rep, actions[:, k], aux, context)
            reps.append(rep)
            auxes.append(aux)
        return torch.stack(reps, 1), torch.stack(auxes, 1)

    def _losses_eager(self, pred_rep, pred_aux, rep, aux):
        """Per-group mean squared error; the loss is the width-weighted mean of the Bryson-weighted groups."""
        blocks = self.representation.loss_blocks
        pred, true = blocks(pred_rep, pred_aux), blocks(rep, aux)
        sq = {k: (pred[k] - true[k]) ** 2 for k in self.weights}
        group = torch.stack([v.mean() for v in sq.values()])
        widths = torch.stack([group.new_full((), v.shape[-1]) for v in sq.values()])
        weights = torch.stack([group.new_full((), self.weights[k]) for k in sq])
        return (group * weights * widths).sum() / widths.sum(), group


def gae_returns(values, last_value, rewards, dones, gamma, lam):
    """GAE returns A_t + V(s_t) of a time-major rollout; a soft done p_t discounts the next state by (1 - p_t) gamma."""
    returns = torch.empty_like(values)
    advantage, next_value = 0., last_value
    for t in reversed(range(values.shape[0])):
        not_done = 1. - dones[t]
        delta = rewards[t] + not_done * gamma * next_value - values[t]
        advantage = delta + not_done * gamma * lam * advantage
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


class PolicyLearner:
    """Actor-critic BPTT: each update imagines ``horizon`` steps from replay start states, maximises the discounted
    survival-masked return plus the clamped critic bootstrap, then fits the critic to the rollout's GAE returns."""

    def __init__(self, actor, critic, wm_env, cfg, device, compile=True):
        self.actor, self.critic, self.wm_env, self.cfg = actor, critic, wm_env, cfg
        self.actor_params = list(actor.parameters())
        self.actor_optimizers = build_optimizers([actor], cfg.lr, betas=(.9, cfg.beta2), device=device)
        self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
        self.v_max = wm_env.max_step_reward / (1 - cfg.gamma)
        cuda = torch.device(device).type == 'cuda'
        self._actor = torch.compile(actor) if compile and cuda else actor
        self._update = CapturedUpdate(self._update_from, self._graph_state)

    def _graph_state(self):
        return (graph_state([self.actor, self.wm_env.dynamics], self.actor_optimizers)
                + graph_state([self.critic], self.critic_optimizers))

    def update(self, starts):
        """``starts``: list of replay start-state dicts (state, prev_action, context, motion_time)."""
        self.actor.train()
        self.wm_env.dynamics.eval()
        self.wm_env.dynamics.requires_grad_(False)
        return self._update({k: torch.stack([s[k] for s in starts]) for k in starts[0]})

    def _update_from(self, starts):
        totals = {}
        n = starts['state'].shape[0]
        for i in range(n):
            for k, v in self._train_batch({k: v[i] for k, v in starts.items()}).items():
                totals[k] = totals[k] + v if k in totals else v
        reward = totals.pop('return') / self.cfg.horizon / n / self.wm_env.representation.dt
        return {'policy/reward': reward} | {f'policy/{k}': v / n for k, v in totals.items()}

    def _train_batch(self, start):
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret, survival, rollout = 0., 1., []
        for t in range(cfg.horizon):
            with torch.autocast('cuda', torch.bfloat16, enabled=obs['state'].is_cuda):
                action = self._actor(obs['state'][:, None], obs['goal']).float()
            nxt, reward, term = self.wm_env.step(action)
            rollout.append((obs['critic'].detach(), reward.detach(), term.detach()))
            ret = ret + cfg.gamma ** t * survival * reward
            if cfg.survival_masking:
                survival = survival * (1 - term)
            obs = nxt
        self.critic.requires_grad_(False)
        value = self.critic(obs['critic']).clamp(max=self.v_max).squeeze(-1)
        alive = survival if cfg.survival_masking else 1. - term
        ret = ret + cfg.gamma ** cfg.horizon * value * alive
        grad_norm = optimize_step(self.actor_optimizers, (-ret).mean(), self.actor_params, 1., cfg.grad_clip_value)
        return {'return': ret.mean().detach(), 'grad_norm': grad_norm, 'value_loss': self._fit_critic(rollout, obs)}

    def _fit_critic(self, rollout, last_obs):
        critic_obs, rewards, dones = (torch.stack(x) for x in zip(*rollout))
        with torch.no_grad():
            values = self.critic(critic_obs)
            last_value = self.critic(last_obs['critic'].detach())
        returns = gae_returns(values, last_value, rewards[..., None], dones[..., None], self.cfg.gamma,
                              self.cfg.lam).clamp(max=self.v_max)
        x, returns = critic_obs.flatten(0, 1), returns.flatten(0, 1)
        perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
        self.critic.requires_grad_(True)
        losses = []
        for _ in range(5):
            for idx in perm.view(4, -1):
                loss = (returns[idx] - self.critic(x[idx])).pow(2).mean()
                optimize_step(self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.)
                losses.append(loss.detach())
        return torch.stack(losses).mean()
