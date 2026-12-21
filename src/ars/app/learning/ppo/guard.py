# SPDX-License-Identifier: Apache-2.0
"""Rollout side of rsl_rl 2.3 PPO for every task (installed by ars.app.learning.ppo.runner): timeout bootstrap from the
final state and the divergence mask.

- Timeouts: a transition that ends by its time limit (extras['time_outs']) gets gamma * V(s_T) added to its reward,
  with s_T the state the episode ended in (extras['final_observations']['critic'], taken before the env reset that
  world; tasks.goal.env.RLEnv.step), normalised with the critic normaliser's current statistics (not updated). rsl_rl's
  own rule adds gamma * V(s_t) of the transition's start state; it is the fallback for envs without final observations
  and for a non-finite V(s_T).
- Mask: a transition the env flags (extras['diverged']: a simulation fault, never a task outcome) or with a non-finite
  reward, critic value or observation is left out of GAE, the advantage normalisation and every minibatch, and its
  reward is zeroed in place (the runner's episode bookkeeping reads the same tensor). A transition into a state whose
  critic value is non-finite bootstraps from its own value (as the time-limit rule does), never from a stand-in.
- ``return_clip`` (method.config return_clip; None, the default: off, as rsl_rl): returns clamped to +-return_clip
  after GAE; the advantages are taken from the clamped returns.

Counters since the last ``pop()``: masked transitions, clamped returns, bootstrapped timeouts, timeouts that fell back
to V(s_t). With nothing masked and no return clip, GAE, advantages and minibatches equal rsl_rl's (same RNG use).
"""
import torch

COUNTS = ('masked', 'clamped_returns', 'timeouts_bootstrapped', 'final_value_fallback')


class Guard:
    def __init__(self, runner, return_clip=None):
        alg = self.alg = runner.alg
        self.runner, self.return_clip = runner, return_clip
        s = self.storage = alg.storage
        self.mask = torch.zeros((s.num_transitions_per_env, s.num_envs), dtype=torch.bool, device=alg.device)
        self.counts = dict.fromkeys(COUNTS, 0)
        self.masked_now = 0
        self._timeouts = torch.zeros(2, dtype=torch.long, device=alg.device)   # bootstrapped, fell back (no host sync)
        self._process, self._generator = alg.process_env_step, s.mini_batch_generator
        alg.process_env_step, alg.compute_returns = self.process_env_step, self.compute_returns
        s.mini_batch_generator = self.mini_batch_generator

    def pop(self):
        bootstrapped, fallback = self._timeouts.tolist()
        self._timeouts.zero_()
        out, self.counts = dict(self.counts, timeouts_bootstrapped=bootstrapped, final_value_fallback=fallback), dict.fromkeys(COUNTS, 0)
        return out

    def _critic_normalizer(self):
        r = self.runner
        return r.privileged_obs_normalizer if r.privileged_obs_type is not None else r.obs_normalizer

    def final_values(self, final):
        """V of the final observations through the critic normaliser without updating it."""
        normalizer = self._critic_normalizer()
        was = normalizer.training
        normalizer.eval()
        try:
            return self.alg.policy.evaluate(normalizer(final.to(self.alg.device))).detach()
        finally:
            normalizer.train(was)

    def process_env_step(self, rewards, dones, infos):
        alg, s = self.alg, self.storage
        m = infos['diverged'].to(alg.device) if 'diverged' in infos else torch.zeros_like(dones, dtype=torch.bool)
        m = m | ~torch.isfinite(rewards)
        m |= ~torch.isfinite(alg.transition.values).all(-1) | ~torch.isfinite(alg.transition.observations).all(-1)
        rewards.masked_fill_(m, 0.)
        self.mask[s.step] = m
        final = (infos.get('final_observations') or {}).get('critic')
        if 'time_outs' not in infos or final is None:
            return self._process(rewards, dones, infos)       # rsl_rl's rule: gamma * V(s_t)
        time_outs = infos['time_outs'].to(alg.device).bool() & ~m
        value = self.final_values(final).squeeze(-1)
        fallback = ~torch.isfinite(value)
        value = torch.where(fallback, alg.transition.values.squeeze(-1), value)
        self._timeouts += torch.stack((time_outs.sum(), (time_outs & fallback).sum()))
        rest = {k: v for k, v in infos.items() if k != 'time_outs'}
        return self._process(rewards + alg.gamma * value * time_outs, dones, rest)

    def compute_returns(self, last_critic_obs):
        alg, s = self.alg, self.storage
        gamma, lam, T = alg.gamma, alg.lam, s.num_transitions_per_env
        m = self.mask.unsqueeze(-1)
        values = torch.nan_to_num(s.values)
        unusable = ~torch.isfinite(s.values)      # (T, W, 1): a value nan_to_num would turn into +-3e38
        last = alg.policy.evaluate(last_critic_obs).detach()
        last = torch.where(torch.isfinite(last), last, values[-1])
        rewards = torch.where(m, 0., s.rewards)
        advantage = torch.zeros_like(last)
        for t in reversed(range(T)):
            following = last if t == T - 1 else torch.where(unusable[t + 1], values[t], values[t + 1])
            live = 1. - s.dones[t].float()
            delta = rewards[t] + live * gamma * following - values[t]
            advantage = torch.where(m[t], 0., delta + live * gamma * lam * advantage)
            s.returns[t] = advantage + values[t]
        if self.return_clip is not None:
            self.counts['clamped_returns'] += int(((s.returns.abs() > self.return_clip) & ~m).sum())
            s.returns.clamp_(-self.return_clip, self.return_clip)
        a = s.returns - values
        if not alg.normalize_advantage_per_mini_batch:
            valid = a[~m]
            a = (a - valid.mean()) / (valid.std() + 1e-8)
        s.advantages = torch.where(m, 0., a)
        self.masked_now = int(self.mask.sum())
        self.counts['masked'] += self.masked_now

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if not self.masked_now:
            yield from self._generator(num_mini_batches, num_epochs)  # rsl_rl's (same RNG use) when nothing is masked
            return
        s, T, W = self.storage, self.storage.num_transitions_per_env, self.storage.num_envs
        keep = ~self.mask.flatten()
        size = T * W // num_mini_batches
        indices = torch.randperm(num_mini_batches * size, requires_grad=False, device=self.alg.device)
        flat = lambda x: x.flatten(0, 1)
        obs = flat(s.observations)
        priv = obs if s.privileged_observations is None else flat(s.privileged_observations)
        fields = [flat(s.actions), flat(s.values), flat(s.advantages), flat(s.returns), flat(s.actions_log_prob),
                  flat(s.mu), flat(s.sigma)]
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                idx = indices[i * size:(i + 1) * size]
                idx = idx[keep[idx]]
                actions, values, advantages, returns, logp, mu, sigma = (x[idx] for x in fields)
                yield obs[idx], priv[idx], actions, values, advantages, returns, logp, mu, sigma, (None, None), None, None


def install(runner, return_clip=None):
    """Attach the guard to a freshly built rsl_rl runner (feed-forward policies; recurrent ones keep rsl_rl's path:
    returns None)."""
    if runner.alg.policy.is_recurrent or getattr(runner.alg, 'rnd', None):
        return None
    return Guard(runner, return_clip)
