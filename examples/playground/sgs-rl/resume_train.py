"""Resume an SGS RL run:

    python resume_train.py <model_<it>.pt> <root run>/rsl_rl train <ars train args>

Same as `ars train` plus:
- <new run dir>/rsl_rl is a symlink to the root run's rsl_rl, so TensorBoard events, model_<it>.pt, guard.jsonl and
  grad_norms.jsonl continue in the root run's directory (one TensorBoard run, one step axis). Keep --output-root outside
  the TensorBoard logdir (TensorBoard follows directory symlinks and would list the root run twice).
- `ars train --resume <model_<it>.pt>` (src ars.app.learning.ppo.runner.restore): policy incl. the heteroscedastic std
  head, optimizer moments and learning rate, observation normalisers, reset-sampler state, BC term schedule and (from
  checkpoints that carry them) the RNG states; the iteration continues at <it> + 1. <new run dir>/resume.json holds the
  sha256 of every restored state from the file vs the runner after loading; a mismatch aborts before training.
- without --njmax, the root run's grown row capacity (<root run>/capacity.json) is the start value (no launch probe).
"""
import json
import os
import sys

from ars.app.learning.ppo import runner as ppo

CKPT, ROOT = os.path.abspath(sys.argv[1]), os.path.realpath(sys.argv[2])
del sys.argv[1:3]

_inner = ppo._runner_class


def runner_class():
    base = _inner()

    class Resumed(base):
        def __init__(self, env, train_cfg, log_dir=None, device='cpu'):
            if log_dir is not None and not os.path.lexists(log_dir):
                os.symlink(ROOT, log_dir)
            super().__init__(env, train_cfg, log_dir=log_dir, device=device)

    return Resumed


ppo._runner_class = runner_class

if __name__ == '__main__':
    from ars.front.cli.main import main
    args = sys.argv[1:] + ['--resume', CKPT]
    record = os.path.join(os.path.dirname(ROOT), 'capacity.json')
    if '--njmax' not in args and os.path.exists(record):
        njmax = json.load(open(record)).get('njmax')
        if njmax:
            args += ['--njmax', str(njmax)]
    raise SystemExit(main(args))
