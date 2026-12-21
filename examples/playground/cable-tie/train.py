"""Train or evaluate the cable-tie profile using the shared PPO runner, BC and deterministic checkpoint watcher."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from backend import FlexTieBackend, PROFILE
from ars.app.learning import eval_watch
from ars.app.learning.ppo import runner
from ars.app.learning.ppo.evaluate import EVAL_EVERY, EVAL_WORLDS, Evaluator
from ars.base.records.artifacts import RunContext


def inputs(profile):
    spec = json.loads(profile.read_text())
    config = spec.pop('backend')
    definition = spec['task'].pop('definition')
    task = SimpleNamespace(document=definition, terminate_on_success=definition['terminate_on_success'])

    def factory(*, worlds, device, use_cuda_graph):
        if not use_cuda_graph:
            raise ValueError('FlexTieBackend requires CUDA graphs')
        return FlexTieBackend(worlds=worlds, device=device, config=config)

    return task, spec, factory


def watch(args):
    task, _, factory = inputs(args.profile)
    worker = None

    def evaluate(model, target):
        nonlocal worker
        if worker is None:
            worker = Evaluator(args.run, None, args.reset_set, args.cache, device=args.device, worlds=args.eval_worlds,
                               backend_task=task, backend_factory=factory)
        worker.write(model, target)
    try:
        eval_watch.watch(args.run, EVAL_EVERY, evaluate, args.parent)
    finally:
        if worker is not None:
            worker.close()


def train(args):
    task, spec, factory = inputs(args.profile)
    context = RunContext.create(task_id='train-cable-tie', candidate_commit=args.candidate, root=args.root, cache=args.cache)
    print(f'RUN_DIR={context.path}', flush=True)
    (context.path/'eval').mkdir()
    argv = [sys.executable, str(Path(__file__).resolve()), 'watch', '--run', str(context.path), '--profile', str(args.profile),
            '--reset-set', str(args.reset_set), '--cache', str(args.cache), '--device', args.eval_device or args.device,
            '--eval-worlds', str(args.eval_worlds), '--parent', str(os.getpid())]
    with (context.path/'eval/watch.log').open('w') as log:
        watcher = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    try:
        result = runner.train(task, task.document, spec, args.reset_set, context, device=args.device, worlds=args.worlds,
                              iterations=args.iterations, seed=args.seed, resume=args.resume,
                              capacity=dict(mode='fixed'), backend_factory=factory,
                              bc=dict(dataset=args.init_bc, config=None))
    finally:
        eval_watch.mark_done(context.path)
        watcher.wait()
    if watcher.returncode:
        raise RuntimeError(f'evaluation watcher exited {watcher.returncode}; see {context.path}/eval/watch.log')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    a, b = subs.add_parser('train'), subs.add_parser('watch')
    for sub in (a,b):
        sub.add_argument('--profile', type=Path, default=PROFILE)
        sub.add_argument('--reset-set', type=Path, required=True)
        sub.add_argument('--device', default='cuda:0')
        sub.add_argument('--cache', type=Path, required=True)
        sub.add_argument('--eval-worlds', type=int, default=EVAL_WORLDS)
    a.add_argument('--root', type=Path, required=True)
    a.add_argument('--candidate', required=True)
    a.add_argument('--init-bc', required=True)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--worlds', type=int)
    a.add_argument('--iterations', type=int)
    a.add_argument('--eval-device')
    a.add_argument('--resume', type=Path)
    b.add_argument('--run', type=Path, required=True)
    b.add_argument('--parent', type=int, required=True)
    args = parser.parse_args()
    (train if args.command == 'train' else watch)(args)


if __name__ == '__main__':
    main()
