# SPDX-License-Identifier: Apache-2.0
"""PPO policy with a state-dependent action std (HeteroscedasticActorCritic) and rl_games' bound loss on the action mean."""
import math

import torch
from rsl_rl.modules import ActorCritic
from torch.distributions import Normal


def bounds_loss(mean, bound=1.):
    """rl_games' bound loss on the action mean: sum over action dims of relu(mu - bound)^2 + relu(-bound - mu)^2, mean
    over the batch (rl_games algos_torch/a2c_continuous.py bound_loss, soft bound 1.1 there; 1 here: the env clips at 1)."""
    return ((mean - bound).clamp(min=0.).square() + (-bound - mean).clamp(min=0.).square()).sum(-1).mean()


class HeteroscedasticActorCritic(ActorCritic):
    """rsl_rl ActorCritic with a state-dependent std: the actor's last layer outputs [mean, log_std]; the log-std rows
    start with zero weights and bias log(init_noise_std), and the std is clamped to [min_action_std, max_action_std].

    ``bounds_loss_coef`` > 0 adds coef * bounds_loss(mean) to the PPO loss: rsl_rl's update has no extra-loss slot, so a
    gradient hook on the mean of each differentiable forward adds that term's gradient (2 coef relu(|mu| - 1) sign(mu)
    / batch) to the backward of the PPO loss. ``bounds_losses`` collects the term's values (Runner.log pops them)."""

    def __init__(self, num_actor_obs, num_critic_obs, num_actions, *, min_action_std, max_action_std,
                 init_noise_std=1., noise_std_type='heteroscedastic', bounds_loss_coef=0., **kwargs):
        super().__init__(num_actor_obs, num_critic_obs, 2 * num_actions, init_noise_std=init_noise_std,
                         noise_std_type='log', **kwargs)
        del self.log_std
        self.noise_std_type = noise_std_type
        self.min_action_std, self.max_action_std = min_action_std, max_action_std
        self.log_max_action_std = math.log(max_action_std)
        self.bounds_loss_coef, self.bounds_losses = bounds_loss_coef, []
        with torch.no_grad():
            self.actor[-1].weight[num_actions:].zero_()
            self.actor[-1].bias[num_actions:].fill_(math.log(init_noise_std))

    def update_distribution(self, observations):
        mean, log_std = self.actor(observations).chunk(2, dim=-1)
        # Bound the exponent before exp: a saturated backward otherwise multiplies zero by infinity.
        std = log_std.clamp(max=self.log_max_action_std).exp().clamp(self.min_action_std, self.max_action_std)
        if self.bounds_loss_coef and mean.requires_grad:
            with torch.no_grad():
                self.bounds_losses.append(float(bounds_loss(mean)))
                extra = 2. * self.bounds_loss_coef / len(mean) * ((mean - 1.).clamp(min=0.) - (-1. - mean).clamp(min=0.))
            mean.register_hook(lambda grad: grad + extra)
        self.distribution = Normal(mean, std)

    def act_inference(self, observations):
        return self.actor(observations).chunk(2, dim=-1)[0]
