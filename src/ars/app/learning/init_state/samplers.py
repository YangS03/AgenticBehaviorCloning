# SPDX-License-Identifier: Apache-2.0
"""Reset-state samplers over a fixed reset set: SGS (arXiv 2610.12465, Sec. 3) and the uniform baseline.

Torch on the training device; no physics. SGS keeps one ring buffer of the last H episode outcomes per reset row
(start configuration) and turns each row's success rate into a sampling distribution, exactly as the paper:

    p_i = mean of row i's buffer (0 before its first outcome)
    Eq. 1  w_i = (p_i + eps)^(kappa*t) * (1 - p_i + eps)^(kappa*(1-t)),  l_i = log(w_i + eps)
    Eq. 2  P(i) = softmax(l / T)
    App. B.2: w_i = max(w_i, eps), T_eff = max(T, 1)

Rows never share outcomes (no cell, bin or family pooling), there are no per-family weights and no rung caps; the
family mix comes from the row counts of the reset set. This is the sampler's only mode besides the uniform baseline.

GROUPS display groups of tau (tau * GROUPS, floor) name the reporting strata (`<family>/bin<k>`, recovery rows of rung r
`<family>/bin<k>/rung<r>`) so curves and plots stay comparable; they play no part in sampling.

Manipulation defaults (base.contracts.learning.rl_task.DEFAULT_SAMPLER, the paper's): H=100, t=0.5, kappa=1, eps=1e-4,
T=2. eps keeps every state reachable, so an unsolved state is still drawn and its estimate still moves. The buffers,
counts and generator are saved in the trainer checkpoint (state_dict).
"""
import math

import torch

GROUPS = 20


def group(tau):
    """Display group of a trajectory time tau in [0, 1]."""
    return min(GROUPS - 1, int(tau * GROUPS))


class ResetSampler:
    """``sample(n)`` state ids, ``record(ids, successes)``, ``stats()``; ``families`` names each state's family."""

    def __init__(self, section, families, *, seed, device, provenance=None):
        self.kind = section['kind']
        self.params = dict(section)
        self.device = torch.device(device)
        self.family_names = sorted(set(families))
        self.family = torch.tensor([self.family_names.index(f) for f in families], dtype=torch.long, device=self.device)
        provenance = provenance if provenance is not None else [{} for _ in families]
        timed = [p.get('tau') if 'trajectory_id' in p else None for p in provenance]
        self.tau = torch.tensor([float('nan') if t is None else float(t) for t in timed], dtype=torch.float64,
                                device=self.device)
        rungs = [p.get('rung', 0) for p in provenance]
        strata = [f"{f}/{p['aperture']}" if 'aperture' in p else
                  f"{f}/bin{group(t)}" + (f'/rung{r}' if r else '') if t is not None else f
                  for f, p, t, r in zip(families, provenance, timed, rungs)]
        self.strata = {name: torch.tensor([s == name for s in strata], device=self.device) for name in sorted(set(strata))}
        names = sorted({p['trajectory_id'] for p in provenance if 'trajectory_id' in p})
        self.trajectory_masks = {name: torch.tensor([p.get('trajectory_id') == name for p in provenance], device=self.device)
                                 for name in names}
        self.earliest = torch.tensor([t is not None and group(t) == 0 for t in timed], device=self.device)
        self.trajectory_earliest = {name: mask & self.earliest for name, mask in self.trajectory_masks.items()}
        count = len(families)
        self.horizon = int(section.get('H', 100))
        self.hits = torch.zeros((count, self.horizon), dtype=torch.bool, device=self.device)
        self.fill = torch.zeros(count, dtype=torch.long, device=self.device)
        self.ptr = torch.zeros(count, dtype=torch.long, device=self.device)
        self.episodes = torch.zeros(count, dtype=torch.long, device=self.device)
        self.draws = torch.zeros(count, dtype=torch.long, device=self.device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.allowed = None   # (count,) bool rows that may be drawn (exclude); None: every row
    STATE = ('hits', 'fill', 'ptr', 'episodes', 'draws')

    def state_dict(self):
        """The sampler's mutable state (outcome rings, counts, generator) for a trainer checkpoint."""
        out = {k: getattr(self, k).clone() for k in self.STATE}
        out['generator'] = self.generator.get_state()
        return out

    def load_state_dict(self, state):
        """Restore state_dict() in place (CUDA graphs hold these tensors)."""
        for k in self.STATE:
            getattr(self, k).copy_(state[k].to(self.device))
        if 'generator' in state:
            self.generator.set_state(state['generator'].cpu() if hasattr(state['generator'], 'cpu') else state['generator'])

    def exclude(self, rows):
        """Never draw the rows of the (count,) bool mask (rows whose goal already holds at the start): they get
        probability 0 and the uniform draw picks among the others."""
        allowed = ~torch.as_tensor(rows, device=self.device, dtype=torch.bool)
        if not allowed.any():
            raise ValueError('every reset row is excluded')
        self.allowed, self._allowed_ids = allowed, torch.nonzero(allowed).squeeze(1)

    def _uniform(self, n):
        if self.allowed is None:
            return torch.randint(self.count, (n,), generator=self.generator, device=self.device)
        return self._allowed_ids[torch.randint(len(self._allowed_ids), (n,), generator=self.generator, device=self.device)]

    @property
    def count(self):
        return len(self.episodes)

    def _estimate(self):
        """(success rate of its own buffer, outcomes in the buffer) per row."""
        hits, fill = self.hits.sum(1).double(), self.fill.double()
        return torch.where(fill > 0, hits / fill.clamp(min=1.), 0.), fill

    def success_rate(self):
        return self._estimate()[0]

    def probabilities(self):
        if self.kind == 'uniform':
            probabilities = torch.full((self.count,), 1. / self.count, dtype=torch.float64, device=self.device)
            if self.allowed is not None:
                probabilities = self.allowed.double() / len(self._allowed_ids)
        else:
            p, k, eps, t = self.success_rate(), self.params['kappa'], self.params['eps'], self.params['t']
            w = (p + eps) ** (k * t) * (1 - p + eps) ** (k * (1 - t))  # Eq. 1
            logits = torch.log(w.clamp(min=eps) + eps)                     # l = log(w + eps), App. B.2 w >= eps
            if self.allowed is not None:
                logits = logits.masked_fill(~self.allowed, -math.inf)
            probabilities = torch.softmax(logits / max(self.params['T'], 1.), 0)  # Eq. 2, App. B.2 T_eff = max(T, 1)
        return probabilities

    def sample(self, n):
        if self.kind == 'uniform':
            ids = self._uniform(int(n))
        else:
            ids = torch.multinomial(self.probabilities(), int(n), replacement=True, generator=self.generator)
        self.draws.index_add_(0, ids, torch.ones_like(ids))
        return ids

    def sample_where(self, mask):
        """Draw one candidate per world, counting only masked worlds."""
        if self.kind == 'uniform':
            ids = self._uniform(len(mask))
        else:
            cdf = self.probabilities().cumsum(0)
            draws = torch.rand(len(mask), dtype=cdf.dtype, generator=self.generator, device=self.device)
            ids = torch.searchsorted(cdf, draws * cdf[-1], right=True).clamp(max=self.count - 1)
        self.draws.index_add_(0, ids, mask.long())
        return ids

    def record_where(self, mask, ids, successes):
        """Append masked outcomes in world order without compacting device tensors."""
        self.episodes.index_add_(0, ids, mask.long())
        count = self.count
        key = torch.where(mask, ids, count)
        order = torch.argsort(key, stable=True)
        key, successes = key[order], successes[order].to(torch.bool)
        counts = torch.zeros(count + 1, dtype=torch.long, device=self.device).index_add_(0, key, torch.ones_like(key))
        first = torch.cumsum(counts, 0) - counts
        position = torch.arange(len(key), device=self.device)
        rank = position - first[key]
        keep = (key < count) & (rank >= counts[key] - self.horizon)
        safe = key.clamp(max=count - 1)
        slot = (self.ptr[safe] + rank) % self.horizon
        # Dropped entries get distinct scratch slots, avoiding duplicate scatter destinations.
        target = torch.where(keep, safe * self.horizon + slot, count * self.horizon + position)
        hits = torch.cat((self.hits.flatten(), torch.zeros_like(successes)))
        hits.scatter_(0, target, successes)
        self.hits.copy_(hits[:count * self.horizon].view_as(self.hits))
        counts = counts[:count]
        self.ptr.copy_((self.ptr + counts) % self.horizon)
        self.fill.copy_((self.fill + counts).clamp(max=self.horizon))

    def record(self, ids, successes):
        """Append one outcome per finished episode; several episodes of one row in a batch go in order."""
        if not len(ids):
            return
        ids, successes = ids.to(self.device), successes.to(self.device, torch.bool)
        self.episodes.index_add_(0, ids, torch.ones_like(ids))
        order = torch.argsort(ids, stable=True)
        units, successes = ids[order], successes[order]
        counts = torch.zeros(self.count, dtype=torch.long, device=self.device).index_add_(0, units, torch.ones_like(units))
        first = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(units), device=self.device) - first[units]
        keep = rank >= counts[units] - self.horizon  # only the last H of one row matter
        slot = (self.ptr[units] + rank) % self.horizon
        self.hits[units[keep], slot[keep]] = successes[keep]
        self.ptr = (self.ptr + counts) % self.horizon
        self.fill = (self.fill + counts).clamp(max=self.horizon)

    def curves(self, totals, draws):
        """Iteration counts by display group of tau, both pooled and per source trajectory."""
        p = self.success_rate()

        def summary(mask):
            episodes, hits = totals[mask].sum(0).tolist()
            return dict(states=int(mask.sum()), episodes=int(episodes), success=hits / episodes if episodes else None,
                        draws=int(draws[mask].sum()), sgs_p=float(p[mask].mean()) if mask.any() else None)

        trajectories = {}
        for name, mask in self.trajectory_masks.items():
            trajectories[name] = dict(overall=summary(mask), earliest_bin=summary(self.trajectory_earliest[name]),
                                      strata={s: summary(m & mask) for s, m in self.strata.items() if (m & mask).any()})
        return dict(strata={s: summary(m) for s, m in self.strata.items()}, trajectories=trajectories,
                    earliest_bin_success=summary(self.earliest)['success'])

    def stats(self):
        """Host summary: per-family seen states, success rate of seen states, draws share; distribution shape."""
        p, support = self._estimate()
        seen, probs = support > 0, self.probabilities()
        families = {}
        for i, name in enumerate(self.family_names):
            mask = self.family == i
            seen_f = mask & seen
            families[name] = dict(states=int(mask.sum()), seen=int(seen_f.sum()), episodes=int(self.episodes[mask].sum()),
                                  success_rate=float(p[seen_f].mean()) if seen_f.any() else 0.,
                                  draw_share=float(self.draws[mask].sum()) / max(1, int(self.draws.sum())),
                                  probability=float(probs[mask].sum()))
        nz = probs[probs > 0]
        return dict(kind=self.kind, states=self.count, seen=int(seen.sum()), episodes=int(self.episodes.sum()),
                    entropy_bits=float(-(nz * torch.log2(nz)).sum()), entropy_max_bits=math.log2(self.count),
                    prob_max=float(probs.max()), prob_min=float(probs.min()),
                    p_hist=torch.histc(p[seen].float(), bins=10, min=0., max=1.).long().tolist() if seen.any() else [0] * 10,
                    families=families)
