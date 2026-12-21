# SPDX-License-Identifier: Apache-2.0
"""The evaluation protocol of every RL task: fixed reset rows, one episode per world, outcome classes.

Rows (``eval_rows``), from the reset set's trajectory rows (provenance tau; recovery rungs and rows that start in the
goal, RLEnv.start_success, left out):
- ``groups`` (default): worlds // GROUPS rows in each display group of tau (init_state.samplers.group), spread evenly
  (np.linspace) over the group's rows sorted by tau; labels bin<k>. An empty group is left out.
- ``nearest``: at each tau (default the GROUPS group centres, labels bin<k>; else tau<value>) the ``per`` rows nearest
  to it, taken in turn from each trajectory, nearest first; their tau is the point's.
- ``families`` N (either mode): also N rows of each generated reset family (rows without tau, rungs excluded), spread
  over the family in index order; labels family:<name>, not part of success_overall.

Episodes (``run_episodes``): one per world from its forced row, torch seed 0, until each world's first episode ends
(success, a fault, or its per-row time limit RLEnv.limit). The policy is the actor mean (deterministic) unless
``--stoch`` (a sample of the actor's distribution); ``--action-noise SIGMA`` adds seeded Gaussian noise (generator seed
0, the same draws for every checkpoint), SIGMA times the actor's per-state std (``--noise-ref std``) or SIGMA in action
units (``abs``). Outcomes (OUT): success; timeout (the time limit), overflow_truncated (ended by a solver buffer
overflow before the limit, rl-task reward.fault truncate); deep_contact (a free-body contact deeper than PEN_M);
nonfinite (non-finite or diverged state); other_abnormal (any other abnormal end). With the rl-task's task.statistics
each episode also carries ``dropped`` (tasks.goal.statistics).

Checkpoints (``Evaluator``, the CLI): the env and PPO config are the run's own (<run>/rl_task.json); ``--spec`` swaps
in another rl-spec's task.randomization (none = nominal) and, when both have one, its init_state.fixed_body_pose ranges
(nominal and held-out tests). MuJoCo-Warp capacities start at the run's (<run>/capacity.json); an overflow during an
evaluation grows that capacity (ppo.capacity.grow), rebuilds the env and evaluates the checkpoint again. Task, reset
set and cache default to the ones `ars train` recorded in <run>/inputs.json. The watcher evaluates every ``every``-th
checkpoint through ars.app.learning.eval_watch into <out>/model_<N><suffix>.json (out default <run>/eval; suffix
-stoch and -noise<SIGMA><ref>); ``--once`` evaluates one. Both write the eval TensorBoard scalars at step N next to
the JSON (tags with the same suffix). ``--record N`` also writes body_q samples (ars.samples.v1, for `ars video`) of up
to N successes of the first label plus one failure, or with ``--record-strata a,b`` the first episode of each listed
label, to <out>/rec-<N>/.

    python -m ars.app.learning.ppo.evaluate <run> [--task task.json --reset-set reset_set.json --cache DIR]
        [--device cuda:0] [--worlds 240] [--rows groups|nearest] [--per 50] [--tau 0.1,0.5] [--families N]
        [--stoch] [--action-noise SIGMA [--noise-ref std|abs]] [--spec RL_SPEC] [--out DIR] [--record N [--record-strata L]]
        [--every 50 [--parent PID] | --once model_<N>.pt]

Training starts no evaluator unless `ars train --eval-device D` is given; it never waits for one.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from ars.app.learning.init_state.samplers import GROUPS, group
from ars.base.contracts.robots.acceptance import PEN_M

OUT = ('success', 'deep_contact', 'nonfinite', 'other_abnormal', 'overflow_truncated', 'timeout')
EVAL_EVERY, EVAL_WORLDS = 50, 240
FAMILY = 'family:'


def eval_rows(manifest, worlds=EVAL_WORLDS, *, mode='groups', per=50, taus=None, families=0, exclude=None):
    """[(row, label, tau)] of the evaluation (module docstring); exclude: (rows,) bool rows never used."""
    timed, generated = {}, {}   # trajectory id -> [(row, tau)]; family -> [row]
    for i, r in enumerate(manifest['index']):
        p = r['provenance']
        if p.get('rung') or (exclude is not None and bool(exclude[i])):
            continue
        if p.get('tau') is not None:
            timed.setdefault(p.get('trajectory_id'), []).append((i, float(p['tau'])))
        elif families > 0:
            generated.setdefault(r['family'], []).append(i)
    if not timed:
        raise ValueError('reset set has no trajectory rows (provenance.tau) to evaluate from')
    out = []
    if mode == 'groups':
        count = worlds // GROUPS
        if count < 1:
            raise ValueError(f'groups evaluation needs at least {GROUPS} worlds')
        rows = sorted((tau, i) for trajectory in timed.values() for i, tau in trajectory)
        for g in range(GROUPS):
            candidates = [(tau, i) for tau, i in rows if group(tau) == g]
            if candidates:
                out += [(candidates[int(k)][1], f'bin{g}', candidates[int(k)][0])
                        for k in np.linspace(0, len(candidates) - 1, count).round()]
    elif mode == 'nearest':
        points = [(f'bin{k}', (k + .5) / GROUPS) for k in range(GROUPS)] if taus is None else [(f'tau{v:g}', float(v)) for v in taus]
        for label, v in points:
            nearest = [sorted(rows, key=lambda row: (abs(row[1] - v), row[0])) for _, rows in sorted(timed.items(), key=lambda kv: str(kv[0]))]
            turns = [rows[k] for k in range(max(map(len, nearest))) for rows in nearest if k < len(rows)][:per]
            out += [(i, label, v) for i, _ in turns]
    else:
        raise ValueError("eval rows: mode 'groups' or 'nearest'")
    for name, rows in sorted(generated.items()):
        pick = rows if len(rows) <= families else [rows[k * len(rows) // families] for k in range(families)]
        out += [(i, FAMILY + name, None) for i in pick]
    return out


def classify(ended):
    """Outcome name per world from the host arrays of run_episodes (success, timeout, deep, nonfinite, length, limit)."""
    out = []
    for w in range(len(ended['success'])):
        if ended['success'][w]:
            out.append('success')
        elif ended['timeout'][w]:
            out.append('timeout' if ended['length'][w] >= ended['limit'][w] else 'overflow_truncated')
        elif ended['deep'][w]:
            out.append('deep_contact')
        elif ended['nonfinite'][w]:
            out.append('nonfinite')
        else:
            out.append('other_abnormal')
    return out


def run_episodes(env, policy, rows, *, frames=False):
    """One episode per world of ``env`` (RLEnv with len(rows) worlds) from its forced reset row; the sampler is bypassed
    for the evaluation (no draws, no outcome records) and restored after. Returns host arrays per world: success,
    timeout, deep, nonfinite, length (policy steps), limit (policy steps), return, max_depth, dropped (with
    task.statistics), outcome; with ``frames`` also body_q per policy step (steps+1, worlds, bodies, 7), held after a
    world's episode ended."""
    W, dev = env.num_envs, env.device
    if len(rows) != W:
        raise ValueError(f'{len(rows)} rows for {W} worlds')
    chosen = torch.as_tensor(rows, dtype=torch.long, device=dev)
    sampler = env.sampler
    saved = sampler.sample, sampler.sample_where, sampler.record_where
    sampler.sample = lambda n: chosen[:n]
    sampler.sample_where = lambda mask: env.state_of        # the next episode of a world starts from its row again
    sampler.record_where = lambda *args, **kwargs: None
    ended_q = {}
    if frames:
        reset_where = env._reset_where

        def capture(mask):   # the state a world ended in, before its reset
            ended_q['body_q'] = env.execution.observe_tensors()['body_q'].clone()
            return reset_where(mask)
        env._reset_where = capture
    try:
        torch.manual_seed(0)
        obs, _ = env.reset()
        limit = (env.limit + env.decimation - 1) // env.decimation
        z = lambda: torch.zeros(W, dtype=torch.bool, device=dev)
        r = dict(success=z(), timeout=z(), deep=z(), nonfinite=z(), length=torch.zeros(W, dtype=torch.long, device=dev),
                 ret=torch.zeros(W, dtype=torch.float64, device=dev), max_depth=torch.zeros(W, device=dev))
        stack = [env.execution.observe_tensors()['body_q'].clone().cpu()] if frames else None
        active = ~z()
        with torch.no_grad():
            for _ in range(env.max_episode_length + 1):
                obs, reward, done, extras = env.step(policy(obs))
                depth = env._signals[:, 0]
                ended = done & active
                success = ended & extras['success']
                timeout = ended & extras['time_outs'].bool() & ~success
                r['success'] |= success
                r['timeout'] |= timeout
                r['deep'] |= ended & ~success & ~timeout & (depth > PEN_M)
                r['nonfinite'] |= ended & ~success & ~timeout & env.diverged
                if 'dropped' in extras:
                    r['dropped'] = r.get('dropped', z()) | (ended & extras['dropped'])
                r['ret'] += torch.where(active, reward.double(), 0.)
                r['length'] += active.long()
                r['max_depth'] = torch.where(active, torch.maximum(r['max_depth'], depth), r['max_depth'])
                if frames:
                    stack.append(torch.where(active.cpu()[:, None, None], ended_q['body_q'].cpu(), stack[-1]))
                active &= ~done
                if not active.any():
                    break
    finally:
        sampler.sample, sampler.sample_where, sampler.record_where = saved
        if frames:
            del env._reset_where   # the class method again
    out = {k: v.cpu().numpy() for k, v in r.items()}
    out['limit'] = limit.cpu().numpy()
    out['outcome'] = classify(out)
    if frames:
        out['frames'] = torch.stack(stack).numpy()
    return out


def summarize(picked, episodes, dt):
    """The evaluation JSON body: by_bin {label: n, tau, OUT rates, dropped, mean_len, steps_success_mean,
    mean_success_s}, success_overall (trajectory rows; family rows not included) and one entry per episode."""
    labels = list(dict.fromkeys(label for _, label, _ in picked))
    outcome = episodes['outcome']
    table = {}
    for label in labels:
        worlds = [w for w, (_, l, _) in enumerate(picked) if l == label]
        won = [int(episodes['length'][w]) for w in worlds if outcome[w] == 'success']
        taus = [picked[w][2] for w in worlds if picked[w][2] is not None]
        table[label] = dict(n=len(worlds), **({'tau': round(float(np.mean(taus)), 4)} if taus else {}),
                            **{o: round(float(np.mean([outcome[w] == o for w in worlds])), 4) for o in OUT},
                            **({'dropped': round(float(np.mean(episodes['dropped'][worlds])), 4)} if 'dropped' in episodes else {}),
                            mean_len=round(float(np.mean(episodes['length'][worlds])), 1),
                            steps_success_mean=round(float(np.mean(won)), 1) if won else None,
                            mean_success_s=round(float(np.mean(won)) * dt, 4) if won else None)
    timed = [w for w, (_, label, _) in enumerate(picked) if not label.startswith(FAMILY)]
    return dict(by_bin=table, success_overall=round(float(np.mean([outcome[w] == 'success' for w in timed])), 4), policy_dt_s=dt,
                episodes=[dict(world=w, row=row, label=label, tau=tau, outcome=outcome[w], length=int(episodes['length'][w]),
                               limit=int(episodes['limit'][w]), ret=float(episodes['ret'][w]),
                               max_depth_m=float(episodes['max_depth'][w]),
                               **({'dropped': bool(episodes['dropped'][w])} if 'dropped' in episodes else {}))
                          for w, (row, label, tau) in enumerate(picked)])


def with_spec(rl, spec):
    """rl (a run's rl_task) evaluated under ``spec``'s task.randomization (none = nominal) and, when both have one, its
    init_state.fixed_body_pose ranges."""
    from ars.base.contracts.learning import randomization
    rl = copy.deepcopy(rl)
    rl['task'].pop('randomization', None)
    if spec['task'].get('randomization'):
        rl['task']['randomization'] = randomization.validate(spec['task']['randomization'])
    if spec['init_state'].get('fixed_body_pose') and rl['init_state'].get('fixed_body_pose'):
        for mine, theirs in zip(rl['init_state']['fixed_body_pose'], spec['init_state']['fixed_body_pose']):
            mine.update({k: [float(v) for v in theirs[k]] for k in ('x_m', 'y_m', 'yaw_deg')})
    return rl


def suffix(stoch=False, noise=0., noise_ref='std'):
    """File and TensorBoard tag suffix of an evaluation mode: -stoch, -noise<SIGMA><ref>."""
    return ('-stoch' if stoch else '') + (f'-noise{noise:g}{noise_ref}' if noise else '')


class Evaluator:
    """Evaluates checkpoints of one run (module docstring) on one env, rebuilt when its capacity must grow."""

    def __init__(self, run, task_path, reset_set_path, cache, *, device='cuda:0', worlds=EVAL_WORLDS, mode='groups', per=50,
                 taus=None, families=0, stoch=False, noise=0., noise_ref='std', spec=None, record=0, record_strata=None,
                 backend_factory=None, backend_task=None):
        from ars.app.learning.tasks.goal.env import ResetSet
        from ars.base.contracts.validate import read_json
        from ars.base.tasks.definition import Goal, load_task
        from ars.app.learning.ppo import runner as ppo
        if noise < 0:
            raise ValueError('action noise must be >= 0')
        self.run, self.cache, self.device = Path(run), str(cache), device
        self.backend_factory = backend_factory
        self.task = load_task(task_path) if backend_task is None else backend_task
        self.reset_set = ResetSet(reset_set_path, device)
        while not (self.run / 'rl_task.json').exists():   # the trainer writes it first
            time.sleep(10)
        self.rl = read_json(self.run / 'rl_task.json')
        if self.rl['init_state']['reset_set'] != self.reset_set.sha256:
            raise ValueError('the reset set differs from the run\'s')
        trained = self.rl['task'].get('definition', {}).get('goal')
        if backend_task is not None and backend_task.document != self.rl['task']['definition']:
            raise ValueError('backend task differs from the training task definition')
        if backend_task is None and trained is not None and Goal.parse(trained) != self.task.goal:
            raise ValueError('task.json Goal differs from the one the run trained with (rl_task.json)')
        if spec is not None:
            self.rl = with_spec(self.rl, read_json(spec))
        self.stages = self.rl['task'].get('statistics', {}).get('stages')
        self.cfg = ppo._merge(ppo.DEFAULT_PPO, self.rl['method']['config'])
        self.cfg['seed'] = 0
        self.stoch, self.noise, self.noise_ref, self.record, self.record_strata = stoch, noise, noise_ref, record, record_strata
        self.suffix = suffix(stoch, noise, noise_ref)
        self.options = dict(worlds=worlds, mode=mode, per=per, taus=taus, families=families or None,
                            spec=None if spec is None else str(spec))
        self.env = self.runner = None
        rows = dict(mode=mode, per=per, taus=taus, families=families)
        self.picked = eval_rows(self.reset_set.manifest, worlds, **rows)
        self.build(*self.run_capacity())
        if self.env.start_success is not None:   # rows that start in the goal are not evaluated either
            picked = eval_rows(self.reset_set.manifest, worlds, **rows, exclude=self.env.start_success.cpu())
            if picked != self.picked:
                self.picked = picked
                self.build(self.env.capacity['njmax'], self.env.capacity['nconmax'])

    def run_capacity(self):
        """The run's current capacities (<run>/capacity.json, grown by training); None: the formula bound."""
        from ars.app.learning.ppo import capacity
        doc = capacity.Record.read(self.run / 'capacity.json') or {}
        return doc.get('njmax'), doc.get('nconmax')

    def build(self, njmax, nconmax):
        from ars.app.learning.ppo import runner as ppo
        from ars.app.learning.tasks.goal.env import RLEnv
        from ars.world.physics.core import assembly
        self.close()
        with assembly.capacity_override(njmax=njmax, nconmax=nconmax):
            backend = (self.backend_factory(worlds=len(self.picked), device=self.device, use_cuda_graph=True)
                       if self.backend_factory else None)
            self.env = RLEnv(self.task, self.rl, self.reset_set, worlds=len(self.picked), device=self.device, cache=self.cache,
                             gamma=self.cfg['algorithm']['gamma'], seed=0, backend=backend)
        self.runner = ppo._runner_class()(self.env, copy.deepcopy(self.cfg), log_dir=None, device=self.device)

    def policy(self):
        """The evaluated policy of the loaded checkpoint (mean, or a sample with stoch; plus the seeded action noise)."""
        runner = self.runner
        policy = runner.get_inference_policy(device=self.device)
        if self.stoch:
            policy = lambda obs: runner.alg.policy.act(runner.obs_normalizer(obs))
        if not self.noise:
            return policy
        generator = torch.Generator(device=self.device)
        generator.manual_seed(0)

        def noisy(obs):
            action = policy(obs)
            scale = self.noise
            if self.noise_ref == 'std':
                runner.alg.policy.update_distribution(runner.obs_normalizer(obs))
                scale = scale * runner.alg.policy.distribution.stddev
            return action + scale * torch.randn(action.shape, generator=generator, device=action.device)
        return noisy

    def evaluate(self, model):
        """The evaluation JSON of one checkpoint (and the episodes' body_q frames with record)."""
        from ars.app.learning.ppo import capacity
        njmax, nconmax = self.run_capacity()
        if (njmax or 0) > (self.env.capacity['njmax'] or 0) or (nconmax or 0) > (self.env.capacity['nconmax'] or 0):
            self.build(max(njmax or 0, self.env.capacity['njmax'] or 0), max(nconmax or 0, self.env.capacity['nconmax'] or 0))
        while True:
            started = time.time()
            self.runner.load(str(model))
            self.env.pop_capacity()   # counts of this evaluation only
            episodes = run_episodes(self.env, self.policy(), [r for r, _, _ in self.picked], frames=bool(self.record))
            used = self.env.pop_capacity()
            grow = {key: capacity.grow(used[key], factor=1.5, bound=used[key + '_bound'])
                    for key, count in (('njmax', 'row_overflow_steps'), ('nconmax', 'contact_overflow_steps'))
                    if used[count] and used[key] is not None and used[key + '_bound'] is not None and used[key] < used[key + '_bound']}
            if not grow:
                break
            print(f'[capacity] eval {model}: overflow, rebuilding with {grow}', flush=True)
            self.build(grow.get('njmax', used['njmax']), grow.get('nconmax', used['nconmax']))
        dt = self.env.decimation / self.env.control_hz
        doc = summarize(self.picked, episodes, dt)
        from ars.app.learning.eval_watch import MODEL
        found = MODEL.search(Path(model).name)
        return dict(model=str(model), iteration=int(found.group(1)) if found else None,
                    **{k: v for k, v in self.options.items() if v is not None}, rows=len(self.picked), seed=0,
                    policy='stochastic' if self.stoch else 'deterministic',
                    action_noise=dict(sigma=self.noise, ref=self.noise_ref) if self.noise else None,
                    max_episode_length=self.env.max_episode_length, wall_s=round(time.time() - started, 1), capacity=used,
                    by_fit_mu=self.by_fit_mu(doc['episodes']), **doc), episodes.get('frames')

    def by_fit_mu(self, episodes):
        """Success by the first shape-friction group's drawn mu, four equal slices of its range (None without one);
        adds fit_mu to each episode."""
        drawn = getattr(self.env.randomization, 'values', {}).get('shape_friction')
        if drawn is None:
            return None
        mu = drawn[:, 0].tolist()
        for e in episodes:
            e['fit_mu'] = round(mu[e['world']], 4)
        edges = np.linspace(*self.rl['task']['randomization']['objects']['shape_friction'][0]['mu'], 5)
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = [e for e in episodes if lo <= e['fit_mu'] <= hi]
            out.append(dict(mu=[round(float(lo), 4), round(float(hi), 4)], n=len(inside),
                            success=float(np.mean([e['outcome'] == 'success' for e in inside])) if inside else None))
        return out

    def write(self, model, out):
        doc, frames = self.evaluate(model)
        Path(out).write_text(json.dumps(doc, indent=1))
        if frames is not None:
            self.write_frames(doc, frames, Path(out).parent / f"rec-{doc['iteration']}{self.suffix}")

    def write_frames(self, doc, frames, folder):
        from ars.base.records.samples import write_samples
        episodes, dt = doc['episodes'], doc['policy_dt_s']
        first = episodes[0]['label']
        if self.record_strata:   # the first episode (any outcome) of each listed label
            pick = [next(e['world'] for e in episodes if e['label'] == s) for s in self.record_strata]
        else:
            pick = ([e['world'] for e in episodes if e['label'] == first and e['outcome'] == 'success'][:self.record]
                    + [e['world'] for e in episodes if e['label'] == first and e['outcome'] != 'success'][:1])
        folder.mkdir(parents=True, exist_ok=True)
        names = self.env.execution.snapshots()[0]['body_names']
        for w in pick:
            e = episodes[w]
            samples = [dict(time_s=k * dt, step=k * self.env.decimation, generation=0, body_names=names,
                            body_q=frames[k, w].astype(np.float64).tolist()) for k in range(e['length'] + 1)]
            write_samples(folder / f"w{w}-{e['label']}-{e['outcome']}-samples.npz", samples)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = self.runner = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def write_inputs(context, *, task, spec, reset_set, bc=None):
    """<run>/inputs.json: absolute paths of the run's inputs and its cache (the evaluator's defaults)."""
    resolve = lambda p: None if p is None else str(Path(p).resolve())
    context.write('inputs.json', dict(task=resolve(task), spec=resolve(spec), reset_set=resolve(reset_set),
                                      cache=resolve(context.cache), bc=resolve(bc)))


def command(run, *, device, every=EVAL_EVERY, worlds=EVAL_WORLDS, parent=None):
    """argv of the evaluator process `ars train --eval-device` starts (inputs from <run>/inputs.json)."""
    import sys
    return [sys.executable, '-m', 'ars.app.learning.ppo.evaluate', str(run), '--device', str(device), '--every', str(every),
            '--worlds', str(worlds), *(['--parent', str(parent)] if parent is not None else [])]


def main(argv=None):
    import os
    from ars.app.learning import eval_watch
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run', type=Path)
    ap.add_argument('--task', type=Path, help='default: <run>/inputs.json')
    ap.add_argument('--reset-set', type=Path, help='default: <run>/inputs.json')
    ap.add_argument('--cache', type=Path, help='default: <run>/inputs.json')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--worlds', type=int, default=EVAL_WORLDS)
    ap.add_argument('--rows', choices=('groups', 'nearest'), default='groups')
    ap.add_argument('--per', type=int, default=50, help='nearest: rows per tau')
    ap.add_argument('--tau', default='', help='nearest: comma list of taus in [0, 1] (default: the group centres)')
    ap.add_argument('--families', type=int, default=0, help='also N rows of each generated reset family')
    ap.add_argument('--stoch', action='store_true', help='sample the actor distribution instead of its mean')
    ap.add_argument('--action-noise', type=float, default=0., help='Gaussian action noise SIGMA (see --noise-ref)')
    ap.add_argument('--noise-ref', choices=('std', 'abs'), default='std',
                    help='std: SIGMA x the actor std at each state; abs: SIGMA in action units')
    ap.add_argument('--spec', type=Path, help="evaluate under this rl-spec's randomization (and fixed_body_pose ranges)")
    ap.add_argument('--out', type=Path, help='directory of the results (default <run>/eval)')
    ap.add_argument('--record', type=int, default=0, help='body_q samples of N successes of the first label + 1 failure')
    ap.add_argument('--record-strata', default='', help='with --record: the first episode of each listed label instead')
    ap.add_argument('--every', type=int, default=EVAL_EVERY)
    ap.add_argument('--parent', type=int, help='trainer PID (default: this process\'s parent)')
    ap.add_argument('--once', type=Path, help='evaluate this checkpoint and exit')
    a = ap.parse_args(argv)
    taus = [float(v) for v in a.tau.split(',')] if a.tau else None
    if taus is not None and not all(0 <= v <= 1 for v in taus):
        raise SystemExit('--tau values lie in [0, 1]')
    recorded = json.loads((a.run / 'inputs.json').read_text(encoding='utf-8')) if (a.run / 'inputs.json').exists() else {}
    task, reset_set, cache = (getattr(a, key) or recorded.get(key) for key in ('task', 'reset_set', 'cache'))
    if None in (task, reset_set, cache):
        ap.error('--task, --reset-set and --cache are needed for a run without inputs.json')
    evaluator = Evaluator(a.run, task, reset_set, cache, device=a.device, worlds=a.worlds, mode=a.rows, per=a.per, taus=taus,
                          families=a.families, stoch=a.stoch, noise=a.action_noise, noise_ref=a.noise_ref, spec=a.spec,
                          record=a.record, record_strata=a.record_strata.split(',') if a.record_strata else None)
    out = a.out or a.run / 'eval'
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.once is not None:
            target = out / f'{a.once.stem}{evaluator.suffix}.json'
            evaluator.write(a.once, target)
            eval_watch.log_result(target, int(eval_watch.MODEL.match(a.once.name).group(1)), evaluator.stages, evaluator.suffix)
            print(json.dumps(dict(out=str(target))), flush=True)
        else:
            eval_watch.watch(a.run, a.every, evaluator.write, a.parent or os.getppid(), out=out, stages=evaluator.stages,
                             suffix=evaluator.suffix)
    finally:
        evaluator.close()


if __name__ == '__main__':
    main()
