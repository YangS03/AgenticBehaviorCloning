# SPDX-License-Identifier: Apache-2.0
"""Update side of rsl_rl 2.3 PPO for every task (installed by ars.app.learning.ppo.runner next to ppo.guard, which owns
the rollout side). The SGS training recipe, formerly patched in by examples/playground/sgs-rl/train.py:

- learning rate: rsl_rl's adaptive KL schedule, bounded to LR_BOUNDS instead of its hardcoded [1e-5, 1e-2];
- gradients: actor and critic parameters clipped separately, each to max_grad_norm on its own norm (rsl_rl clips them
  together); a minibatch whose gradient norm is non-finite is skipped (no optimizer change: weights and Adam moments
  stay as they were);
- observation normalisers: rows that are non-finite or beyond OBS_ABS_MAX do not update the statistics.

Counters and means since the last ``pop()``: skipped updates, rejected observation rows, gradient norms before
clipping, clip scales, the rollout KL of the last update.
"""
import contextlib
import math
import types

import torch

LR_BOUNDS = (1e-4, 1e-3)
OBS_ABS_MAX = 1e6


def clamp_lr(alg, bounds=LR_BOUNDS):
    """Every assignment to alg.learning_rate is clamped to bounds; the optimizer reads that value right after (rsl_rl
    ppo.py), so the schedule itself is rsl_rl's."""
    lo, hi = bounds
    cls = type(alg)

    def setter(self, value):
        self.__dict__['_ars_lr'] = min(hi, max(lo, float(value)))

    lr = alg.__dict__.pop('learning_rate')
    alg.__class__ = type(cls.__name__, (cls,), {'learning_rate': property(lambda self: self.__dict__['_ars_lr'], setter)})
    alg.learning_rate = lr
    for group in alg.optimizer.param_groups:
        group['lr'] = alg.learning_rate


def rollout_kl(alg, chunk=65536):
    """Mean KL(old || new) over the last rollout: the collecting policy (storage mu/sigma) against the current one, the
    Gaussian KL rsl_rl's adaptive schedule uses per minibatch. Read-only."""
    s = alg.storage
    obs, mu, sigma = s.observations.flatten(0, 1), s.mu.flatten(0, 1), s.sigma.flatten(0, 1)
    total = 0.
    with torch.no_grad():
        for i in range(0, len(obs), chunk):
            alg.policy.update_distribution(obs[i:i + chunk])
            new_mu, new_sigma = alg.policy.action_mean, alg.policy.action_std
            old_mu, old_sigma = mu[i:i + chunk], sigma[i:i + chunk]
            kl = torch.sum(torch.log(new_sigma / old_sigma + 1e-5)
                           + (old_sigma.square() + (old_mu - new_mu).square()) / (2. * new_sigma.square()) - .5, dim=-1)
            total += float(kl.sum())
    return total / len(obs)


class Stability:
    def __init__(self, runner):
        self.runner, alg = runner, runner.alg
        self.alg = alg
        self.groups = {'actor': [], 'critic': []}
        for name, p in alg.policy.named_parameters():
            self.groups['critic' if name.startswith('critic') else 'actor'].append(p)
        self.norms = {k: [] for k in ('actor', 'critic', 'total', 'actor_scale', 'critic_scale')}
        self.counts = dict(skipped_update=0, obs_rows_rejected=0)
        clamp_lr(alg)
        for normalizer in (runner.obs_normalizer, runner.privileged_obs_normalizer):
            if hasattr(normalizer, 'update'):
                normalizer.update = types.MethodType(self._normalizer_update(type(normalizer).update), normalizer)
        update = alg.update

        def guarded_update(*args, **kwargs):
            with self._split_clip():
                return update(*args, **kwargs)

        alg.update = guarded_update

    def _normalizer_update(self, update):
        def guarded(normalizer, x):
            ok = torch.isfinite(x).all(1) & (x.abs() <= OBS_ABS_MAX).all(1)
            bad = int((~ok).sum())
            self.counts['obs_rows_rejected'] += bad
            if not bad:
                return update(normalizer, x)
            if bad < len(x):
                update(normalizer, x[ok])
        return guarded

    @contextlib.contextmanager
    def _split_clip(self):
        """rsl_rl's update calls torch.nn.utils.clip_grad_norm_ once per minibatch; during the update it is this split
        clip (the original is restored after)."""
        utils, original = torch.nn.utils, torch.nn.utils.clip_grad_norm_

        def clip(parameters, max_norm, *args, **kwargs):
            parameters = [p for p in parameters if p.grad is not None]
            sq = {k: sum(float(p.grad.detach().square().sum()) for p in v if p.grad is not None) for k, v in self.groups.items()}
            total = (sq['actor'] + sq['critic']) ** .5
            if not math.isfinite(total):
                for p in parameters:     # Adam's step() skips parameters without .grad: weights and moments unchanged
                    p.grad = None
                self.counts['skipped_update'] += 1
                return torch.tensor(total)
            self.norms['total'].append(total)
            for k in ('actor', 'critic'):
                self.norms[k].append(sq[k] ** .5)
                self.norms[f'{k}_scale'].append(min(1., max_norm / max(sq[k] ** .5, 1e-12)))
                original(self.groups[k], max_norm, *args, **kwargs)
            return torch.tensor(total)

        utils.clip_grad_norm_ = clip
        try:
            yield
        finally:
            utils.clip_grad_norm_ = original

    def pop(self):
        """Counters and mean gradient norms since the last pop, the current learning rate and the rollout KL."""
        out = dict(self.counts, lr=float(self.alg.learning_rate), kl=rollout_kl(self.alg))
        out.update({f'grad_norm_{k}': (sum(v) / len(v) if v else None) for k, v in self.norms.items()})
        self.counts = dict.fromkeys(self.counts, 0)
        for v in self.norms.values():
            v.clear()
        return out


def install(runner):
    return Stability(runner)
