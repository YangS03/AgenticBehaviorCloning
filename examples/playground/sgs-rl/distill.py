"""Distil a trained SGS PPO teacher into an image + proprioception student (ars.app.learning.distill).

    python distill.py <task.json> <reset_set.json> <cache> --spec <rl-spec.json>
        --teacher <run>/rsl_rl/model_<it>.pt --config <distill-spec.json> [--mode bc|dagger|opd] [--seed 0]
        [--worlds 256] [--device cuda:0] --out <dir>

The environment is the teacher's own (RLEnv with the rl spec's task.statistics, rl task rebuilt from the rl spec and the reset
set). The teacher is the PPO checkpoint's actor: mean and std of its Gaussian on its (normalised) observation. The
student sees only proprioception (``student_fields``, no object or goal state) and the images of ``cameras``; until
the RL env exposes camera observations the images come from the keypoint stub (distill.images.KeypointCameras):
coloured blobs at the board corners, the shafts, the part and the fingertips, seen by a wrist camera on the TCP body
and by a third-person camera whose pose is re-drawn every episode. Auxiliary targets (``aux``): board pose (x, y, yaw
as sin/cos), the part position in the world and relative to the TCP, and the goal error.

Evaluation (every ``runner.eval_every`` iterations): one episode per world from the real-start rows of the reset set
(trajectory time tau <= ``eval.tau_max``, spread evenly), student mean, plus the same with a random-action perturbation. Writes
<out>/curve.jsonl, <out>/student.pt and <out>/config.json (the resolved config, inputs and their sha256).
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ars.app.learning.distill import images as _images
from ars.app.learning.distill.runner import Distiller
from ars.app.learning.distill.sources import DataSource
from ars.app.learning.distill.student import Student
from ars.app.learning.ppo import runner as _ppo
from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
from ars.base.contracts.validate import read_json
from ars.base.tasks.definition import load_task


DEFAULTS = dict(
    student_fields=['joints.q', 'joints.qd', 'tcp.pose', 'prev_action', 'action.reference'],
    board='board/board', part=None, shafts=[], fingers=[],
    cameras=[dict(mount='tcp', pose=[0., .06, -.1, 0., 0., 0., 1.]),
             dict(eye_box_m=[[.35, -.35, .3], [.6, .35, .6]], target_m=[0., 0., .03], target_jitter_m=.04)],
    image=dict(size=64, fov_deg=70., blob_px=3.),
    board_half_m=.105, eval=dict(tau_max=.1),
    student={}, source={}, runner={})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SGSDistillEnv:
    """ars RLEnv as a distill.runner.DistillEnv."""

    def __init__(self, env, reset_set, fields, aux, tau_max):
        self.env, self.fields, self.aux_bodies = env, fields, aux
        self.num_envs, self.max_episode_steps = env.num_envs, env.max_episode_length
        self.aux_layout = [('board', 4, 'value'), ('part', 3, 'value'), ('part_tcp', 3, 'value'),
                           ('goal_error', env.observe(['goal.error']).shape[1], 'value')]
        ids = [i for i, (f, r) in enumerate(zip(reset_set.families, reset_set.manifest['index']))
               if f == 'trajectory' and r['provenance'].get('tau', 2.) <= tau_max]
        if not ids:
            raise SystemExit(f'reset set has no trajectory rows at tau <= {tau_max}')
        rows = [ids[int(round(k))] for k in np.linspace(0, len(ids) - 1, self.num_envs)]
        self.eval_rows = torch.tensor(rows, device=env.device)
        self._sample = env.sampler.sample, env.sampler.sample_where
        self.obs = None

    def body_q(self):
        return self.env.execution.observe_tensors()['body_q']

    def reset(self):
        self.obs, _ = self.env.reset()

    def evaluation(self, on):
        s = self.env.sampler
        if on:
            s.sample = lambda n: self.eval_rows[:n]
            s.sample_where = lambda mask: self.env.state_of
        else:
            s.sample, s.sample_where = self._sample

    def teacher_obs(self):
        return self.obs

    def proprio(self):
        return self.env.observe(self.fields)

    def aux(self):
        q = self.body_q()
        board, part = q[:, self.aux_bodies['board']], q[:, self.aux_bodies['part'], :3]
        x, y, z, w = board[:, 3:7].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tcp = self.env.reward.tcp(q)
        return torch.cat((board[:, :2], yaw.sin()[:, None], yaw.cos()[:, None], part, part - tcp,
                          self.env.observe(['goal.error'])), 1)

    def step(self, action):
        self.obs, _, done, extras = self.env.step(action)
        return done.bool(), extras['success'].bool()


def bench(runner, denv, steps):
    """Collection cost by part, CUDA-synchronised: env step, teacher, proprio + aux, images, student act."""
    import time
    sync = torch.cuda.synchronize
    parts = dict(env_step=0., teacher=0., proprio_aux=0., images=0., student=0.)
    runner._start_histories(runner.frame)
    for k in range(steps + 5):
        if k == 5:
            parts = {n: 0. for n in parts}
        sync(); t = time.perf_counter()
        runner._student_act(); runner._advance(runner.frame, torch.zeros(denv.num_envs, dtype=torch.bool, device=runner.device))
        sync(); t1 = time.perf_counter()
        denv.step(runner.frame['t_mean']); sync(); t2 = time.perf_counter()
        with torch.no_grad():
            runner.teacher(denv.teacher_obs())
        sync(); t3 = time.perf_counter()
        denv.proprio(); denv.aux(); sync(); t4 = time.perf_counter()
        runner.images(); sync(); t5 = time.perf_counter()
        for n, d in zip(parts, (t2 - t1, t3 - t2, t4 - t3, t5 - t4, t1 - t)):
            parts[n] += d
    per = {n: round(v / steps * 1e3, 2) for n, v in parts.items()}
    total = sum(per.values())
    print(json.dumps(dict(worlds=denv.num_envs, ms_per_step=per, total_ms=round(total, 2),
                          frames_per_s=round(denv.num_envs / total * 1e3, 1),
                          mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', type=Path)
    ap.add_argument('reset_set', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('--spec', type=Path, required=True, help='the teacher run rl spec')
    ap.add_argument('--teacher', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--mode', choices=('bc', 'dagger', 'opd'), default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--worlds', type=int, default=256)
    ap.add_argument('--iterations', type=int, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--learner-device', default=None, help='learn on another GPU (default: --device)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', action='store_true', help='first evaluate the teacher on the same starts')
    ap.add_argument('--bench', type=int, default=0, help='time N collection steps by part (synchronised) and exit')
    args = ap.parse_args()
    config = {**DEFAULTS, **read_json(args.config)}
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f'distill config: unknown keys {sorted(unknown)}')
    if args.mode:
        config['source'] = {**config['source'], 'mode': args.mode}
    if args.iterations:
        config['runner'] = {**config['runner'], 'iterations': args.iterations}
    if args.learner_device:
        config['runner'] = {**config['runner'], 'learner_device': args.learner_device}
    dev = args.device
    torch.manual_seed(args.seed)

    task = load_task(args.task)
    rs = ResetSet(args.reset_set, dev)
    rl = _ppo.rl_task(json.loads(args.task.read_text()), read_json(args.spec), rs.sha256)
    cfg = _ppo._merge(_ppo.DEFAULT_PPO, rl['method']['config'])
    cfg['seed'] = args.seed
    env = RLEnv(task, rl, rs, worlds=args.worlds, device=dev, cache=str(args.cache), gamma=cfg['algorithm']['gamma'],
                seed=args.seed)
    ppo = _ppo._runner_class()(env, copy.deepcopy(cfg), log_dir=None, device=dev)
    ppo.load(str(args.teacher))
    actor = ppo.alg.policy
    actor.eval()

    def teacher(obs):
        actor.update_distribution(ppo.obs_normalizer(obs))
        return actor.distribution.mean, actor.distribution.stddev

    names = env.execution.snapshots()[0]['body_names']
    index = lambda name: names.index(name) if name in names else next(
        i for i, n in enumerate(names) if n.split('/')[-1] == name.split('/')[-1])
    board = index(config['board'])
    part = int(env.subjects[0]) if config['part'] is None else index(config['part'])
    tcp_body = int(env.reward.inputs.tcp_body)
    h = config['board_half_m']
    points = [(board, [sx * h, sy * h, 0.], colour) for (sx, sy), colour in
              zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]))]
    points += [(index(s), [0., 0., 0.], [1, 0, 1]) for s in config['shafts']]
    points += [(part, [0., 0., 0.], [1, 1, 1]), (part, [.015, 0., 0.], [0, 1, 1])]
    points += [(index(f), [0., 0., 0.], [1, .5, 0]) for f in config['fingers']]
    specs = [dict(c, mount=tcp_body) if c.get('mount') == 'tcp' else c for c in config['cameras']]
    cams = _images.KeypointCameras(specs, points, worlds=args.worlds, device=dev, seed=args.seed,
                                   size=config['image']['size'], fov_deg=config['image']['fov_deg'],
                                   blob_px=config['image']['blob_px'])
    denv = SGSDistillEnv(env, rs, config['student_fields'], dict(board=board, part=part), config['eval']['tau_max'])
    denv.reset()
    student = Student({**config['student'], 'cameras': len(specs)}, proprio=denv.proprio().shape[1],
                      actions=env.num_actions, aux=denv.aux_layout).to(dev)
    source = DataSource(config['source'], worlds=args.worlds, device=dev, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'config.json').write_text(json.dumps(dict(
        config=config, mode=source.mode, seed=args.seed, worlds=args.worlds, device=dev,
        inputs={k: dict(path=str(p), sha256=sha256(p)) for k, p in
                dict(task=args.task, reset_set=args.reset_set, spec=args.spec, teacher=args.teacher,
                     config=args.config).items()},
        bodies=dict(board=board, part=part, tcp=tcp_body, points=points, names=names)), indent=1))
    runner = Distiller(denv, teacher, student, source, config['runner'], images=_images.OnBodies(cams, denv.body_q),
                       out=args.out, device=dev, log=lambda line: print(json.dumps(line), flush=True))
    if args.bench:
        bench(runner, denv, args.bench)
        return
    if args.reference:
        reference = dict(teacher=runner.evaluate(actor='teacher'),
                         teacher_perturbed=runner.evaluate(runner.config['perturb'], actor='teacher'))
        print(json.dumps(reference), flush=True)
        (args.out / 'teacher.json').write_text(json.dumps(reference))
    runner.run()


if __name__ == '__main__':
    main()
