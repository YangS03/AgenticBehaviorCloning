"""The data source of distillation: who drives each environment step, which episodes are kept, how the buffer is
managed and which KL direction the learner uses. One mode per method, all behind ``DataSource``:

- ``bc`` (OmniReset distillation): the teacher drives (beta = 1); only successful episodes are committed; the buffer
  aggregates; forward KL(teacher || student).
- ``dagger`` (Ross et al. 2011): ``warmup`` iterations of bc, then each step is driven by the teacher with probability
  beta_i, by the student otherwise (the mixture policy beta_i pi* + (1 - beta_i) pi_i); beta_i = beta0 * decay**j with
  j = i - warmup (beta0 = 1: the first iteration after the warm start is pure teacher data); the teacher labels every
  visited state; every episode is committed after the warm start; the buffer aggregates all iterations; forward KL.
- ``opd`` (on-policy distillation): ``warmup`` iterations of bc, then the student drives alone (beta = 0); every
  episode is committed to a fresh buffer each iteration (no aggregation); per-step reverse KL(student || teacher) on
  the student's own states, mixed with ``forward_weight`` x forward KL.

The executed teacher action is its mean plus ``teacher_noise`` x its std x N(0, 1) (default 0); the student acts with
its mean (``student_action: mean``) or a sample (``sample``).
"""
import torch

MODES = ('bc', 'dagger', 'opd')
DEFAULTS = dict(mode='bc', beta0=1., decay=.5, warmup=1, forward_weight=0., teacher_noise=0., student_action='mean')


class DataSource:
    def __init__(self, config, *, worlds, device, seed=0):
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'distill source: unknown keys {sorted(unknown)}')
        self.config = c = {**DEFAULTS, **config}
        if c['mode'] not in MODES:
            raise ValueError(f'distill source mode: one of {MODES}')
        if c['student_action'] not in ('mean', 'sample'):
            raise ValueError("distill source student_action: 'mean' or 'sample'")
        self.mode, self.worlds, self.device = c['mode'], worlds, torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.iteration = 0

    # ------------------------------------------------------------------ schedule
    def beta(self, iteration=None):
        """Probability that the teacher drives a step in this iteration."""
        i = self.iteration if iteration is None else iteration
        c = self.config
        if self.mode == 'bc':
            return 1.
        if i < c['warmup']:
            return 1.
        if self.mode == 'dagger':
            return float(c['beta0'] * c['decay'] ** (i - c['warmup']))
        return 0.

    def warm(self, iteration=None):
        """The warm start of dagger and opd runs as bc."""
        i = self.iteration if iteration is None else iteration
        return self.mode == 'bc' or i < self.config['warmup']

    def fresh(self, iteration=None):
        """On-policy distillation after its warm start learns from this iteration's frames only."""
        return self.mode == 'opd' and not self.warm(iteration)

    def begin(self, iteration, ring=None):
        """Start collection iteration ``iteration``; empties ``ring`` (when given) if it must be fresh."""
        self.iteration = iteration
        if ring is not None and self.fresh():
            ring.clear()

    # ------------------------------------------------------------------ acting and keeping
    def act(self, teacher, student):
        """Executed actions (W, A) and the teacher-driven mask (W,) from (mean, std) of teacher and student."""
        noise = lambda like: torch.randn(like.shape, generator=self.generator, device=self.device)
        t_mean, t_std = teacher
        s_mean, s_std = student
        a_teacher = t_mean + self.config['teacher_noise'] * t_std * noise(t_mean) if self.config['teacher_noise'] else t_mean
        a_student = s_mean + s_std * noise(s_mean) if self.config['student_action'] == 'sample' else s_mean
        beta = self.beta()
        if beta >= 1:
            driven = torch.ones(self.worlds, dtype=torch.bool, device=self.device)
        elif beta <= 0:
            driven = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
        else:
            driven = torch.rand(self.worlds, generator=self.generator, device=self.device) < beta
        return torch.where(driven[:, None], a_teacher, a_student), driven

    def keep(self, done, success):
        """Which ending episodes are committed: successful ones only in bc (and the warm start), all otherwise."""
        return success if self.warm() else torch.ones_like(done)

    def reverse_weight(self, iteration=None):
        """Weight of reverse KL in the action loss (1 - it on forward KL) for frames of iteration ``iteration``."""
        if self.mode != 'opd' or self.warm(iteration):
            return 0.
        return 1. - self.config['forward_weight']
