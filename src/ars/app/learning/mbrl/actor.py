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
# Ported from hybridrobotics/supermimic@5fb9229 src/supermimic/models.py (build_mlp, MultiEncoderAE); see ../NOTICE.
# Changed: one goal encoder per task without slot mixing. The Normalizer matches rsl_rl's EmpiricalNormalization
# buffers and update rule.
"""The SuperMimic actor: a goal encoder (tanh-bounded latent) and a decoder over the latent and the normalized state
history. Parameter names match SuperMimic checkpoints, so ``load`` reads an exported ``actor.pt``."""
import torch
from torch import nn


def build_mlp(inputs, hidden, outputs):
    """inputs -> (Linear -> LayerNorm -> GELU) per hidden width -> Linear(outputs)."""
    layers = []
    for width in hidden:
        layers += [nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU()]
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class Normalizer(nn.Module):
    """Running mean/std normalization: (x - mean) / (std + eps), updated from batches by ``update``."""

    def __init__(self, dim, eps=1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer('_mean', torch.zeros(1, dim))
        self.register_buffer('_var', torch.ones(1, dim))
        self.register_buffer('_std', torch.ones(1, dim))
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        total = self.count + n
        rate = n / total
        mean, var = x.mean(0, keepdim=True), x.var(0, unbiased=False, keepdim=True)
        delta = mean - self._mean
        self._mean.add_(rate * delta)
        self._var.add_(rate * (var - self._var + delta * (mean - self._mean)))
        self._std.copy_(self._var.sqrt())
        self.count.copy_(total)


class Actor(nn.Module):
    def __init__(self, obs_dim, goal_dims, action_dim, *, latent_dim=32, hidden_dims=(2048, 1024, 512, 256),
                 history_length=1):
        super().__init__()
        self.obs_dim, self.history_length = obs_dim, history_length
        self.obs_normalizer = Normalizer(obs_dim)
        self.goal_normalizers = nn.ModuleDict({k: Normalizer(d) for k, d in goal_dims.items()})
        self.encoders = nn.ModuleDict({k: build_mlp(d, hidden_dims, latent_dim) for k, d in goal_dims.items()})
        self.decoder = build_mlp(latent_dim + history_length * obs_dim, hidden_dims, action_dim)

    def forward(self, history, goal, task='motion'):
        """history (B, history_length, obs_dim), newest last; goal (B, goal_dim) of ``task``."""
        z = torch.tanh(self.encoders[task](self.goal_normalizers[task](goal)))
        return self.decoder(torch.cat([z, self.obs_normalizer(history).flatten(1)], -1))

    @classmethod
    def load(cls, path, device='cpu'):
        """An actor from an exported checkpoint: {'state_dict', 'config': obs_dim, goal_dims, action_dim, latent_dim,
        hidden_dims, history_length}."""
        data = torch.load(path, map_location=device, weights_only=True)
        c = data['config']
        actor = cls(c['obs_dim'], c['goal_dims'], c['action_dim'], latent_dim=c['latent_dim'],
                    hidden_dims=tuple(c['hidden_dims']), history_length=c['history_length'])
        actor.load_state_dict(data['state_dict'])
        return actor.to(device).eval()
