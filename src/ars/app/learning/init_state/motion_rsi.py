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
# ReturnSampler is ported from hybridrobotics/supermimic@5fb9229 src/supermimic/runners/reset_sampling.py; the bin
# layout and the frame draw follow mjlab's MotionCommand (mjlab_research@379c55e tasks/tracking/mdp/commands.py,
# bin_count and _sample_bins). See ../NOTICE.
"""Reference-state initialisation over a concatenated motion timeline: where a tracking episode starts.

``MotionBins`` cuts the timeline into bins of about 0.2 s and draws reset frames from a per-bin distribution.
``ReturnSampler`` measures V[b], the discounted return the policy earns from bin b on its own rollouts, and turns it
into that distribution: a uniform explore share, a softmax focus on the bins with low return, and a keep share on the
bins the focus has concentrated on, so a hard motion that is learned keeps some practice.
"""
from dataclasses import dataclass

import torch


class MotionBins:
    """Bins of a motion timeline of ``frame_count`` frames at ``step_dt`` per frame."""

    def __init__(self, frame_count, step_dt, device, generator=None):
        self.frame_count = int(frame_count)
        self.bin_count = int(self.frame_count // (0.2 / step_dt)) + 1
        self.device, self.generator = device, generator
        self.probs = torch.full((self.bin_count,), 1. / self.bin_count, device=device)

    def bins(self, frames):
        return frames * self.bin_count // self.frame_count

    def set_distribution(self, probs):
        probs = probs.clamp(min=0)
        total = probs.sum()
        if probs.numel() != self.bin_count or not torch.isfinite(total) or total <= 0:
            raise ValueError('a reset distribution needs bin_count non-negative entries with a positive sum')
        self.probs = probs / total

    def draw(self, count):
        """``count`` frames: a bin from the distribution, then a uniform frame inside it (never the last frame)."""
        bins = torch.multinomial(self.probs, count, replacement=True, generator=self.generator)
        total = self.frame_count - 1
        lo, hi = bins * total // self.bin_count, (bins + 1) * total // self.bin_count
        jitter = torch.rand(count, device=self.device, generator=self.generator)
        return lo + (jitter * (hi - lo)).long()


@dataclass
class ReturnSamplerCfg:
    gamma: float = 0.99  # discount of the measured return; v_max = max_step_reward / (1 - gamma)
    horizon: int = 20  # steps per update; each world's last horizon steps bootstrap from V where the window ends
    memory: int = 256  # a bin's earlier samples count at most this many times against each update's new ones
    steepness: float = 25.0  # softmax gain on V / v_max
    explore: float = 0.5  # share of resets spread uniformly over all bins
    keep: float = 0.1  # share of resets in proportion to the summed square of the focus each bin received


class ReturnSampler:
    def __init__(self, cfg, bins, num_worlds, max_step_reward):
        assert 0. < cfg.gamma < 1., f'gamma must be in (0, 1), got {cfg.gamma}'
        assert cfg.explore + cfg.keep < 1., 'explore + keep must leave room for focus'
        self.cfg, self.bins = cfg, bins
        device, n = bins.device, bins.bin_count
        self.v_max = max_step_reward / (1. - cfg.gamma)
        self.value = torch.full((n,), self.v_max, device=device)  # a bin reads v_max until it is first measured
        self.count = torch.zeros(n, device=device)
        self.effort = torch.zeros(n, dtype=torch.float64, device=device)  # summed over the run: float64
        shape = (num_worlds, cfg.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=device)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0

    def record(self, frames, rewards, terminated, clip_end, timed_out):
        """Buffer one step: each world's frame before the step, its reward, and how its episode ended (a fall
        terminates; the clip's last frame and the time limit truncate). Every ``horizon`` steps V is updated and the
        bins get the new reset distribution (returned); otherwise returns None."""
        col = self._step
        self._frames[:, col], self._rewards[:, col] = frames, rewards
        self._terminated[:, col], self._clip_end[:, col], self._timed_out[:, col] = terminated, clip_end, timed_out
        self._step += 1
        if self._step < self.cfg.horizon:
            return None
        self._step = 0
        self._update()
        probs = self._distribution()
        self.bins.set_distribution(probs)
        return probs

    def _dones(self):
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self):
        """Discounted return of every buffered step (backwards, lambda 1). Where an episode ends, and at the buffer's
        last step, the return continues from the state after the step: nothing after a fall; the mean of V after a
        clip's last frame; V at the next frame's bin after a time-out or the buffer's end."""
        gamma, bins = self.cfg.gamma, self.bins
        next_frames = (self._frames + 1).clamp(max=bins.frame_count - 1)
        next_value = torch.where(self._terminated, 0.,
                                 torch.where(self._clip_end, self.value.mean(), self.value[bins.bins(next_frames)]))
        dones = self._dones()
        returns = torch.empty_like(self._rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.cfg.horizon)):
            next_return = torch.where(dones[:, t], next_value[:, t], next_return)
            returns[:, t] = self._rewards[:, t] + gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self):
        """Fold the buffer into V: a world's visits to one bin within one episode give one sample, their mean
        return; a bin's earlier samples count at most ``memory`` times."""
        returns, dones, n = self._returns(), self._dones(), self.bins.bin_count
        worlds, horizon = dones.shape
        episode = torch.cumsum(dones.long(), 1) - dones.long()
        key = (torch.arange(worlds, device=dones.device)[:, None] * horizon + episode) * n + self.bins.bins(self._frames)
        keys, inverse, visits = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
        samples = torch.zeros(keys.numel(), device=returns.device).scatter_add_(0, inverse, returns.reshape(-1)) / visits
        bins = keys % n
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.cfg.memory) + new
        self.value = torch.where(new > 0, self.value + (total - new * self.value) / self.count, self.value)

    def _distribution(self):
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, 0)
        self.effort += focus.double().square()
        keep = (self.effort / self.effort.sum()).float()
        return cfg.explore / self.bins.bin_count + (1. - cfg.explore - cfg.keep) * focus + cfg.keep * keep

    def stats(self):
        p = self.bins.probs
        entropy = -(p * p.clamp(min=1e-12).log()).sum() / torch.log(torch.tensor(float(max(len(p), 2))))
        return dict(value_mean=float(self.value.mean()), value_min=float(self.value.min()),
                    measured_bins=int((self.count > 0).sum()), entropy=float(entropy), top_prob=float(p.max()))
