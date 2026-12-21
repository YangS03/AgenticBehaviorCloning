"""Stage-one bit insertion using the shared PPO runner and checkpoint evaluator."""
import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import backend
import params
import scene
from ars.app.learning import eval_watch
from ars.app.learning.ppo import evaluate, runner
from ars.base.records.artifacts import RunContext

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('ARS_EXPERIMENT_DATA', 'data')) / 'yam-screw-expert-cs-v2'
SOURCE = DATA / 'derived/rl-unify-parity-v1/stage-bit-v4/reset_set.json'


@lru_cache(maxsize=1)
def model():
    p = params.nominal(0)
    return scene.compile_scene(p)[0], p


def factory(*, worlds, device, use_cuda_graph=True):
    cfg = json.loads((HERE / 'backend-bit.json').read_text())
    m, p = model()
    return backend.ScrewBackend(m, p, worlds=worlds, device=device, use_cuda_graph=use_cuda_graph,
                               stage=cfg['stage'], nconmax=cfg['mujoco_nconmax'], njmax=cfg['mujoco_njmax'])


def documents():
    task = json.loads((HERE / 'task.json').read_text())
    task['name'] = 'yam-screw-bit-into-driver'
    task['goal'] = dict(kind='object_state', subject='yam_screw.bit_seated_released', lower=.5, upper=1.5)
    task['instructions'] = ['Pick up the driver and bit, seat the bit in the socket, and release the bit.']
    return task, json.loads((HERE / 'rl-spec-bit.json').read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['train', 'eval'])
    ap.add_argument('run', type=Path)
    ap.add_argument('--reset-set', type=Path, required=True)
    ap.add_argument('--bc', type=Path)
    ap.add_argument('--worlds', type=int)
    ap.add_argument('--iterations', type=int)
    ap.add_argument('--watch', action='store_true', help=f"evaluate every {evaluate.EVAL_EVERY} iterations and the final checkpoint")
    ap.add_argument('--parent', type=int)
    ap.add_argument('--once', type=Path)
    args = ap.parse_args()
    task, spec = documents()
    obj = backend.task_of(task)
    if args.command == 'train':
        if not args.bc:
            ap.error('stage-one training needs --bc')
        args.run.mkdir(parents=True, exist_ok=False)
        import subprocess
        sha = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
        ctx = RunContext(args.run, args.run/'cache', args.run/'tmp', task['name'], args.run.name, sha)
        ctx.write('stage.json', dict(stage='bit_into_driver', commit=sha, reset_set=str(args.reset_set), bc=str(args.bc)))
        watcher = None
        if args.watch:
            import sys
            cmd = [sys.executable, str(Path(__file__).resolve()), 'eval', str(args.run),
                   '--reset-set', str(args.reset_set), '--parent', str(os.getpid())]
            with (args.run/'eval-watch.log').open('w') as log:
                watcher = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            runner.train(obj, task, spec, args.reset_set, ctx, device='cuda:0', worlds=args.worlds,
                         iterations=args.iterations, backend_factory=factory, capacity={'mode':'fixed'},
                         bc=dict(dataset=args.bc, config=None))
        finally:
            eval_watch.mark_done(args.run)
            if watcher is not None:
                watcher.wait()
    else:
        ev = evaluate.Evaluator(args.run, None, args.reset_set, args.run/'cache', worlds=args.worlds or 240,
                                backend_factory=factory, backend_task=obj)
        try:
            if args.once:
                out = args.run/'eval'
                out.mkdir(exist_ok=True)
                ev.write(args.once, out/(args.once.stem+'.json'))
            else:
                eval_watch.watch(args.run, evaluate.EVAL_EVERY, ev.write, args.parent or os.getppid())
        finally:
            ev.close()


if __name__ == '__main__':
    main()
