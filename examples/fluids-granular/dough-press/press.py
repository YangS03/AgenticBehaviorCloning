"""Press a 4 x 4 x 3 cm dough block with a 2 x 2 cm plate, release it and measure the dent it keeps."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).with_name('scene.json')
HZ = 60
HALF_PLATE, HALF_THICK = .01, .005  # plate face half width and half thickness
# Slide targets (m) per phase: rest, press 1.5 cm down (face 1 cm into the 3 cm block), hold, lift 2 cm, settle.
PHASES = ((.25, 0., 0.), (.5, 0., -.015), (.25, -.015, -.015), (.4, -.015, .02), (.6, .02, .02))


def surface(q, rest):
    """95th-percentile height of the particles that started under the plate centre and of those along the rim."""
    under = np.all(np.abs(rest[:, :2]) < .6 * HALF_PLATE, axis=1)
    rim = np.abs(rest[:, :2]).max(1) > .016
    return float(np.percentile(q[under, 2], 95)), float(np.percentile(q[rim, 2], 95))


def occupied(q, spacing):
    return len(np.unique(np.floor(q / spacing).astype(np.int64), axis=0))


def press(execution, samples=None):
    """Runs the phases; returns the measured dent, volume change and health. samples: SampleColumns to fill."""
    rest = execution.state_0.particle_q.numpy().copy()
    spacing = execution.particle_report['entities'][0]['spacing_m']
    plate = next(i for i, label in enumerate(execution.model.body_label) if label.endswith('plate'))
    lowest, ms = np.inf, []
    for seconds, start, end in PHASES:
        frames = round(seconds * HZ)
        for i in range(frames):
            target = start + (end - start) * (i + 1) / frames
            execution.robots.set_actuator_controls('rig', {'press': target})
            clock = perf_counter()
            execution.step()
            wp.synchronize_device(execution.model.device)
            ms.append(1000 * (perf_counter() - clock))
            lowest = min(lowest, float(execution.state_0.body_q.numpy()[plate, 2]) - HALF_THICK)
            if samples is not None and i % 2 == 1:
                samples.append(execution.snapshot())
    wp.synchronize_device(execution.model.device)
    q, v = execution.state_0.particle_q.numpy(), execution.state_0.particle_qd.numpy()
    (under0, rim0), (under, rim) = surface(rest, rest), surface(q, rest)
    health = execution.snapshot()['run_health']
    return dict(dent_m=(under0 - under) - (rim0 - rim), pressed_m=under0 - lowest, under_top_m=under, rim_top_m=rim,
                rim_drop_m=rim0 - rim, volume_ratio=execution.solver.pbf.volume_ratios()['dough'],
                occupancy_ratio=occupied(q, spacing) / occupied(rest, spacing), speed_max_mps=float(np.abs(v).max()),
                lowest_z_m=float(q[:, 2].min()), nonfinite=health['nonfinite'],
                pass_through=health['particle_pass_through'], particles=len(q),
                ms_per_frame=float(np.mean(ms[10:])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--samples', type=Path, help='write snapshots for ars video')
    args = parser.parse_args()
    config, _ = load_project(SCENE)
    e = compile_scene(config, device=args.device, use_cuda_graph=False, cache=args.cache)
    try:
        samples = None
        if args.samples:
            from ars.base.records.samples import SampleColumns, write_columns
            samples = SampleColumns()
            samples.append(e.snapshot())
        out = press(e, samples)
        if samples is not None:
            args.samples.parent.mkdir(parents=True, exist_ok=True)
            write_columns(args.samples, samples)
        print(json.dumps(dict(**e.particle_report, **out)))
    finally:
        e.close()


if __name__ == '__main__':
    main()
