"""Pour 120 mL of rice from a rim-hinged cup into a basin (granular MPM, one-way)."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from ars.base.records.samples import SampleColumns, write_columns
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).with_name('scene.json')
_spec = importlib.util.spec_from_file_location('liquid_pour', Path(__file__).parents[1]/'liquid-pour/pour.py')
_liquid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_liquid)


def pour(execution, samples=None):
    """The liquid-pour tilt (0 -> 1.95 rad over 0.5-2.5 s, held to 4 s); returns mean ms per 60 Hz frame."""
    return _liquid.pour(execution, samples)


def measure(execution, initial_mass):
    """Fractions, wall pass-throughs, lost particles and mass of the finite active particles."""
    snap = execution.snapshot()
    row = snap['particle_regions']['rice']
    execution.solver.pbf.check()
    q = execution.state_0.particle_q.numpy()
    finite = np.isfinite(q).all(axis=1)
    mass = execution.model.particle_mass.numpy()
    return dict(fractions=row['fractions'], active=row['active'], pass_through=snap['run_health']['particle_pass_through'],
                nonfinite=snap['run_health']['nonfinite'], mass_ratio=float(mass[finite].sum()/initial_mass),
                below_floor=int((q[finite, 2] < -.0025).sum()),
                max_speed_mps=snap['run_health'].get('particle_max_speed'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--samples', type=Path)
    args = parser.parse_args()
    config, _ = load_project(SCENE)
    e = compile_scene(config, device='cuda:0', use_cuda_graph=True, cache=args.cache)
    try:
        if not e.captured:
            raise RuntimeError(e.capture_error)
        initial = float(e.model.particle_mass.numpy().sum())
        samples = SampleColumns() if args.samples else None
        ms = pour(e, samples)
        if samples is not None:
            args.samples.parent.mkdir(parents=True, exist_ok=True)
            write_columns(args.samples, samples)
        print(json.dumps(dict(**e.particle_report, **measure(e, initial), mean_ms_per_frame=ms)))
    finally:
        e.close()


if __name__ == '__main__':
    main()
