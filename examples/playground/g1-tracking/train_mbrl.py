"""Train a G1 tracking policy with SuperMimic's model-based loop (ars.app.learning.mbrl) on ARS physics.

    python train_mbrl.py --motions '<glob>' --out RUN_DIR [--worlds 4096] [--max-seconds 11400] [--sampling return]

RUN_DIR gets curves.jsonl (one line per 100 control steps), runner.json and snap/<elapsed s>/actor.pt every 300 s
(the sim2sim.py eval format). Training randomises foot friction, torso centre of mass and encoder bias per world.
"""
import argparse
import glob
import json
import time
from dataclasses import replace
from pathlib import Path

STARTED = time.time()

from ars.app.learning.mbrl.runner import Runner, RunnerCfg  # noqa: E402
from ars.app.learning.tasks.motion_tracking.env import MotionTrackingEnv, TrackingSpec  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--motions', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--worlds', type=int, default=4096)
    p.add_argument('--max-seconds', type=float)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--sampling', default='return', choices=('return', 'uniform'))
    p.add_argument('--snapshot-s', type=float, default=300.)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--cache', default=str(HERE / '.cache'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    import torch
    torch.manual_seed(a.seed)
    task = json.loads((HERE / 'tracking.json').read_text())
    env = MotionTrackingEnv(REPO / task['pack'], sorted(glob.glob(a.motions)), TrackingSpec.from_dict(task['spec']),
                            num_worlds=a.worlds, cache=a.cache, device=a.device, seed=a.seed)
    cfg = replace(RunnerCfg(), sampling=a.sampling, snapshot_s=a.snapshot_s, compile=not a.no_compile)
    runner = Runner(env, cfg, a.out, a.device, started=STARTED)
    print(f'setup {time.time() - STARTED:.0f} s', flush=True)
    steps = runner.run(max_steps=a.max_steps, max_seconds=a.max_seconds)
    print(f'stopped after {steps} control steps, {time.time() - STARTED:.0f} s', flush=True)


if __name__ == '__main__':
    main()
