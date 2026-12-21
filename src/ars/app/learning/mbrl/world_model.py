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
# Ported from hybridrobotics/supermimic@5fb9229 src/supermimic/models.py (Dynamics), envs/world_model_env.py
# (WorldModelEnv), sim_context.py (the range normalisation) and replay_buffer.py (ReplayBuffer.sample); see ../NOTICE.
# Changed: one motion task, rep_state actor input (history length 1), plain tensor dicts instead of TensorDict.
"""The learned world model: a dynamics network over the generalized-coordinate state, the differentiable
imagination environment the policy trains in, and the replay buffer of real transitions."""
import torch
from torch import nn

from ars.app.learning.mbrl.actor import Normalizer, build_mlp


def context_scale(ranges):
    """(mean, half width) of each randomised parameter's range; widths at or below 1e-3 count as constant (scale 1)."""
    mean = torch.tensor([(lo + hi) / 2 for lo, hi in ranges])
    half = torch.tensor([(hi - lo) / 2 if (hi - lo) / 2 > 1e-3 else 1. for lo, hi in ranges])
    return mean, half


class Dynamics(nn.Module):
    """(rep_state, raw action, aux_state, sim context) -> (next_aux, next_rep). The raw action becomes the joint
    target ``action x scale + offset`` before normalisation; the MLP runs in bfloat16."""

    def __init__(self, representation, num_actions, context_dim, action_scale, action_offset, hidden_dims):
        super().__init__()
        self.representation = representation
        self.register_buffer('action_scale', action_scale.clone())
        self.register_buffer('action_offset', action_offset.clone())
        self.state_normalizer = Normalizer(representation.rep_state_dim)
        self.action_normalizer = Normalizer(num_actions)
        self.mlp = build_mlp(representation.rep_state_dim + num_actions + context_dim, hidden_dims,
                             representation.prediction_dim)

    def proc(self, action):
        return action * self.action_scale + self.action_offset

    def forward(self, rep, action, aux, context):
        x = torch.cat([self.state_normalizer(rep), self.action_normalizer(self.proc(action)), context], -1)
        with torch.autocast('cuda', torch.bfloat16, enabled=x.is_cuda):
            prediction = self.mlp(x).float()
        return self.representation.apply_prediction(aux, rep, prediction)


class WorldModelEnv:
    """Imagined tracking episodes: the dynamics replaces physics and the reference clip supplies goals, reward and a
    soft termination; ``reference(frames)`` gives the tracked reference bodies. Observations: ``state`` (the actor's rep_state), ``goal`` (the actor goal) and ``critic``
    (rep_state, full goal, sim context)."""

    def __init__(self, dynamics, motion, reference, *, max_step_reward, height_limit, gravity_limit, softness):
        if softness <= 0:
            raise ValueError(f'termination softness must be positive, got {softness}')
        self.dynamics, self.representation, self.motion, self.reference = dynamics, dynamics.representation, motion, reference
        self.max_step_reward, self.height_limit, self.gravity_limit, self.softness = (
            max_step_reward, height_limit, gravity_limit, softness)

    def reset(self, start):
        """Start from replay samples: dict with state (full_state), prev_action, context, motion_time."""
        rep = self.representation
        self.aux = rep.aux_state(start['state']).detach()
        self.rep = rep.represent(start['state']).detach()
        self.last_action = start['prev_action'].detach()
        self.context, self.motion_times = start['context'], start['motion_time']
        self._update_goal()
        return self.observe()

    def step(self, action):
        """Advance one step; reward and termination score the new state against the frame the action was chosen
        for. Returns (observation, reward, termination probability)."""
        self.aux, self.rep = self.dynamics(self.rep, action, self.aux, self.context)
        term = self._term_prob()
        reward = self.representation.reward(self.aux, self.rep, action, self.last_action, self.target)
        self.last_action = action
        nxt = self.motion_times + 1  # clamped at a clip's end
        ends = self.motion.ends
        at_end = ends[torch.searchsorted(ends, nxt).clamp(max=ends.numel() - 1)] == nxt
        self.motion_times = torch.where(at_end, self.motion_times, nxt)
        self._update_goal()
        return self.observe(), reward, term

    def observe(self):
        return {'state': self.rep, 'goal': self.actor_goal,
                'critic': torch.cat([self.rep, self.full_goal, self.context], -1)}

    def _term_prob(self):
        pos, q = self.target[0][..., 0, :], self.target[1][..., 0, :]
        height = (pos[..., 2] - self.aux[..., 2]).abs()
        # gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit wxyz quaternion
        tilt = ((2 * (q[..., 1:3] ** 2).sum(-1) - 1) - (2 * (self.aux[..., 4:6] ** 2).sum(-1) - 1)).abs()
        error = torch.maximum(height / self.height_limit, tilt / self.gravity_limit)
        return torch.sigmoid((error - 1.) / self.softness)

    def _update_goal(self):
        t, mo = self.motion_times, self.motion
        self.target = self.reference(t)
        content, rel_pos, rel_ori = mo.goal(t, self.aux[..., :3], self.aux[..., 3:7])
        self.full_goal = torch.cat([content, rel_pos, rel_ori], -1)
        self.actor_goal = torch.cat([content, rel_ori], -1)


class ReplayBuffer:
    """Per-world circular buffer of transitions; samples windows that do not cross an episode end."""

    def __init__(self, schema, size, num_worlds, device):
        """schema: name -> (dim or 0 for a scalar, dtype); must hold 'terminated' and 'truncated'."""
        self.size, self.num_worlds, self.device = size, num_worlds, device
        self.count, self._step = 0, 0
        self.storage = {k: torch.zeros((num_worlds, size, dim) if dim else (num_worlds, size), dtype=dtype, device=device)
                        for k, (dim, dtype) in schema.items()}

    def insert(self, fields):
        for k, v in self.storage.items():
            v[:, self._step] = fields[k]
        self._step = (self._step + 1) % self.size
        self.count = min(self.size, self.count + 1)

    def sample(self, length, batch):
        """``batch`` windows of ``length`` consecutive steps of one world, none ending an episode before its last."""
        n, size, worlds = self.count, self.size, self.num_worlds
        base = self._step if n == size else 0
        ages = torch.arange(size, device=self.device)
        ended = (self.storage['terminated'] | self.storage['truncated'])[:, (base + ages) % size].long()
        c = torch.cat([ended.new_zeros(worlds, 1), ended.cumsum(1), ended.new_zeros(worlds, length - 1)], 1)
        valid = (c[:, length - 1:length - 1 + size] == c[:, :size]) & (ages + length - 1 < n)
        csum = valid.cumsum(1)
        total = csum[:, -1]
        world = torch.multinomial((total > 0).float(), batch, replacement=True)
        u = (torch.rand(batch, device=self.device) * total[world].float()).long()
        start = torch.searchsorted(csum[world], u[:, None], right=True).squeeze(-1)
        slot = (base + start[:, None] + torch.arange(length, device=self.device)) % size
        return {k: v[world[:, None], slot] for k, v in self.storage.items()}
