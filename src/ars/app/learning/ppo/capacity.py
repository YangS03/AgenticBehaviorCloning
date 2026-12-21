# SPDX-License-Identifier: Apache-2.0
"""Automatic MuJoCo-Warp capacities for RL training (task-agnostic).

Every world has a fixed buffer of constraint rows (njmax) and a share of one contact pool (nconmax x worlds). Too
large is slow (the solver runs over the allocated rows), too small overflows: the world's episode is truncated
(RLEnv). Physics is unchanged; only these two numbers are chosen here.

- Launch sizing (``probe``, ``launch_capacity``): a short run of a small RLEnv built at the formula bounds
  (assembly.mujoco_capacity: njmax = rows of the contacts one world may hold, nconmax = the per-world peak share), from
  reset rows spread over the whole reset set (every family, every trajectory time), with expert-like actions (the
  next row of the same expert trajectory) and with uniform random actions. njmax = clamp(ceil(peak rows x margin),
  floor, bound of the training nconmax). Contacts are measured and reported; nconmax stays the scene's declared or
  sized value.
- Growth during training (``Trigger``, ``grow``): RLEnv.pop_capacity counts the world-steps that overflowed rows or
  the contact pool per iteration. A kind grows (x factor, clamped to its bound) after overflowing in ``consecutive``
  iterations in a row or at a rate of at least ``rate`` of the iteration's world-steps; a single overflowed step does
  not grow anything (truncation already handles it). The trainer then rebuilds the env (ars.app.learning.ppo.runner).

``capacity.json`` in the run directory holds the current values and every decision (eval processes read it).
"""
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

KINDS = {'rows': ('njmax', 'row_overflow_steps'), 'contacts': ('nconmax', 'contact_overflow_steps')}


@dataclass
class Options:
    """Capacity options of a training run. mode 'auto': launch probe + growth; 'grow': no probe (start from njmax /
    nconmax or the scene values), growth on; 'fixed': the scene values (or njmax / nconmax) for the whole run."""
    mode: str = 'auto'
    njmax: int = None          # start value (skips the probe for njmax); None = probe (auto) or the scene value
    nconmax: int = None        # start value; None = the scene's declared or sized value
    margin: float = 1.5
    floor: int = 256
    factor: float = 1.5
    consecutive: int = 2
    rate: float = 1e-4
    probe_worlds: int = 256
    probe_steps: int = 64
    probe_seed: int = 0

    def __post_init__(self):
        if self.mode not in ('auto', 'grow', 'fixed'):
            raise ValueError(f'capacity mode {self.mode!r}: expected auto, grow or fixed')
        if self.margin < 1 or self.factor <= 1 or self.consecutive < 1 or self.rate <= 0 or self.probe_worlds < 2:
            raise ValueError(f'capacity options out of range: {self}')

    @classmethod
    def parse(cls, value):
        return value if isinstance(value, cls) else cls(**(value or {}))


def size(peak, *, margin, floor, bound):
    """Capacity for a measured peak: ceil(peak x margin), at least floor, at most bound."""
    return int(min(bound, max(floor, math.ceil(peak * margin))))


def grow(current, *, factor, bound):
    """The next capacity after an overflow: ceil(current x factor), at most bound (current when already there)."""
    return int(min(bound, max(current + 1, math.ceil(current * factor))))


class Trigger:
    """Growth rule per kind (rows, contacts) over the per-iteration counts of RLEnv.pop_capacity."""

    def __init__(self, consecutive=2, rate=1e-4):
        self.consecutive, self.rate = consecutive, rate
        self.streak = {kind: 0 for kind in KINDS}
        self.at_bound = set()

    def update(self, counts):
        """{kind: reason} of the kinds to grow after this iteration's counts (RLEnv.pop_capacity; empty: none). A kind
        already at its bound (counts[<capacity>] >= counts[<capacity>_bound]) is never returned: it keeps training at
        the bound, its overflowing worlds truncated, and is listed once in ``at_bound``."""
        out = {}
        steps = max(counts['world_steps'], 1)
        for kind, (capacity, key) in KINDS.items():
            n = counts[key]
            self.streak[kind] = self.streak[kind] + 1 if n else 0
            reason = None
            if n > 1 and n / steps >= self.rate:   # one overflowed world-step never grows anything
                reason = f'{n} of {steps} world-steps overflowed (rate {n / steps:.2e} >= {self.rate:g})'
            elif self.streak[kind] >= self.consecutive:
                reason = f'overflow in {self.streak[kind]} consecutive iterations ({n} world-steps now)'
            if reason is None:
                continue
            bound = counts.get(capacity + '_bound')
            if bound is not None and counts[capacity] >= bound:
                if kind not in self.at_bound:
                    self.at_bound.add(kind)
                    print(f'[capacity] {capacity} {counts[capacity]} is at its bound: not grown ({reason})', flush=True)
                continue
            out[kind] = reason
        return out

    def reset(self, kinds):
        for kind in kinds:
            self.streak[kind] = 0

    def state_dict(self):
        return dict(streak=dict(self.streak))

    def load_state_dict(self, state):
        self.streak.update(state['streak'])


class Record:
    """<run>/capacity.json: options, the current per-world njmax / nconmax, their bounds, the launch probe and every
    resize (iteration, kind, old -> new, the counts that triggered it)."""

    def __init__(self, path, options):
        self.path = Path(path)
        self.doc = dict(schema='ars.capacity.v1', options=asdict(options), njmax=None, nconmax=None, bounds=None,
                        probe=None, resizes=[])

    def write(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.doc, indent=1))
        tmp.replace(self.path)

    @staticmethod
    def read(path):
        path = Path(path)
        return json.loads(path.read_text()) if path.exists() else None


# ------------------------------------------------------------------ launch probe
def stratified_rows(reset_set, worlds):
    """``worlds`` reset rows spread over the reset set: every family gets a share of the worlds proportional to its size
    but at least one (while worlds allow), spread evenly over its rows ordered by (recovery rung, trajectory time), so
    every family and every part of the trajectories is represented. Returns (rows (worlds,), order (all rows, by
    family, rung, time))."""
    index = reset_set.manifest['index']
    key = lambda i: (index[i]['family'], index[i]['provenance'].get('rung', 0), index[i]['provenance'].get('tau', 0.))
    order = sorted(range(len(index)), key=key)
    families = {}
    for i in order:
        families.setdefault(index[i]['family'], []).append(i)
    names = sorted(families, key=lambda f: -len(families[f]))
    share = {f: int(k < worlds) for k, f in enumerate(names)}
    for _ in range(worlds - sum(share.values())):   # the rest in proportion to family size
        f = max(names, key=lambda f: len(families[f]) / (share[f] + 1))
        share[f] += 1
    picks = []
    for f in sorted(names):
        rows, n = families[f], share[f]
        picks += [rows[(k * len(rows)) // n] if n <= len(rows) else rows[k % len(rows)] for k in range(n)]
    return np.asarray(picks), np.asarray(order)


def expert_successors(reset_set):
    """(next_row, t_s) per reset row: the following row (by recorded time) of the same expert trajectory, or the row
    itself where there is none (last row, recovery rungs, generated families); t_s the row's recorded time."""
    index = reset_set.manifest['index']
    n = len(index)
    nxt, t = np.arange(n), np.zeros(n)
    traj = {}
    for i, r in enumerate(index):
        p = r['provenance']
        t[i] = p.get('t_s', 0.)
        if 'trajectory_id' in p and 't_s' in p and not p.get('rung'):
            traj.setdefault(p['trajectory_id'], []).append(i)
    for rows in traj.values():
        rows.sort(key=lambda i: t[i])
        for a, b in zip(rows[:-1], rows[1:]):
            nxt[a] = b
    return nxt, t


class _ProbeRows:
    """Row choice of the probe env (replaces its sampler's sample / sample_where): the stratified rows first; a
    finished world then takes the row ``worlds`` places further in ``order``."""

    def __init__(self, env, rows, order):
        self.env, dev = env, env.device
        self.rows, self.order = torch.as_tensor(rows, device=dev), torch.as_tensor(order, device=dev)
        position = {int(r): k for k, r in enumerate(order)}
        self.start = torch.as_tensor([position[int(r)] for r in rows], device=dev)
        self.cursor = self.start.clone()

    def sample(self, n):
        self.cursor = self.start.clone()
        return self.rows[:n]

    def sample_where(self, mask):
        self.cursor = torch.where(mask, (self.cursor + len(self.rows)) % len(self.order), self.cursor)
        return torch.where(mask, self.order[self.cursor], self.env.state_of)


def _expert_action(env, nxt, t, start_row, start_t, elapsed):
    """Expert-like action per world: towards the recorded command (ctrl) of the trajectory row at the world's
    elapsed time plus one policy period (arm and gripper through the env's own action map); hold (0) without one."""
    from . import bc
    W = env.num_envs
    row = start_row.copy()
    goal = start_t + elapsed + env.decimation / env.control_hz
    for _ in range(64):
        step = (nxt[row] != row) & (t[nxt[row]] <= goal)
        if not step.any():
            break
        row = np.where(step, nxt[row], row)
    action = torch.zeros((W, env.num_actions), device=env.device)
    ctrl = env.reset_set.columns.get('ctrl')
    if ctrl is None:
        return action
    moving = torch.as_tensor(row != start_row, device=env.device)
    target = ctrl[torch.as_tensor(row, device=env.device)]
    view = env.backend.view()
    arm, _ = bc.arm_action(env, target[:, env.arm], view)
    action[:, :arm.shape[1]] = arm
    if len(env.grip):
        action[:, arm.shape[1]] = bc.gripper_action(env, target[:, env.grip], env.setpoints.target[:, env.grip_ch])
    return torch.where(moving[:, None], action, 0.)


def probe(env, *, steps, seed=0):
    """Peak constraint rows and contacts of ``env`` (built for probing, see launch_capacity) over ``steps`` policy
    steps of expert-like actions, then ``steps`` of uniform random actions, each phase from the stratified rows."""
    W, dev = env.num_envs, env.device
    rows, order = stratified_rows(env.reset_set, W)
    nxt, t = expert_successors(env.reset_set)
    stand_in = _ProbeRows(env, rows, order)   # the probe env is thrown away: its sampler is replaced in place
    env.sampler.sample, env.sampler.sample_where = stand_in.sample, stand_in.sample_where
    generator = torch.Generator(device=dev)
    generator.manual_seed(seed)
    phases = {}
    started = time.time()
    with torch.no_grad():
        for phase in ('expert', 'random'):
            env.reset()
            env.pop_capacity()
            start_row, start_t = env.state_of.cpu().numpy(), t[env.state_of.cpu().numpy()]
            for _ in range(steps):
                if phase == 'expert':
                    elapsed = env.episode_length_buf.cpu().numpy() * env.decimation / env.control_hz
                    action = _expert_action(env, nxt, t, start_row, start_t, elapsed)
                else:
                    action = torch.rand((W, env.num_actions), generator=generator, device=dev) * 2 - 1
                _, _, done, _ = env.step(action)
                if done.any():   # restarted worlds follow their new row from its own time
                    d = done.cpu().numpy()
                    start_row = np.where(d, env.state_of.cpu().numpy(), start_row)
                    start_t = np.where(d, t[start_row], start_t)
            phases[phase] = env.pop_capacity()
    peak = lambda k: max(p[k] for p in phases.values())
    return dict(worlds=W, steps_per_phase=steps, wall_s=time.time() - started, phases=phases,
                max_world_rows=peak('max_world_rows'), max_world_contacts=peak('max_world_contacts'),
                max_mean_contacts=peak('max_mean_contacts'),
                overflowed=any(p['row_overflow_steps'] or p['contact_overflow_steps'] for p in phases.values()))


def launch_capacity(build_env, options, train_worlds):
    """(njmax, nconmax, report) to train with. ``build_env(worlds)`` builds an RLEnv; it is called inside
    assembly.capacity_override. mode 'fixed' / 'grow' or a given njmax: no probe."""
    from ars.world.physics.core import assembly
    options = Options.parse(options)
    if options.mode != 'auto' or options.njmax is not None:
        return options.njmax, options.nconmax, None
    started = time.time()
    with assembly.capacity_override(njmax='bound', nconmax='bound'):
        env = build_env(min(options.probe_worlds, train_worlds))
    try:
        built = time.time() - started
        report = probe(env, steps=options.probe_steps, seed=options.probe_seed)
        # the bound for the training nconmax (the scene's value unless given), per world (independent of world count)
        if env.execution is None:
            raise ValueError('the capacity probe needs a backend with an ARS world execution (give njmax and nconmax)')
        bounds = env.execution.mujoco_capacity(nconmax=options.nconmax)['report']
    finally:
        env.close()
        del env
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    njmax = size(report['max_world_rows'], margin=options.margin, floor=options.floor, bound=bounds['njmax_bound'])
    report.update(build_s=built, total_s=time.time() - started, margin=options.margin, floor=options.floor,
                  njmax_bound=bounds['njmax_bound'], nconmax=bounds['nconmax'], nconmax_bound=bounds['nconmax_bound'],
                  njmax=njmax, peak_over_bound=report['max_world_rows'] * options.margin > bounds['njmax_bound'])
    return njmax, options.nconmax, report
