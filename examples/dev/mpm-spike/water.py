"""Cup-scale calibration of Newton 1.7 water-like MPM; no particle clamping."""
import argparse
import json
import time
import cProfile
import pstats
from pathlib import Path

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverImplicitMPM
from newton.examples.mpm.example_mpm_water_dam_break import Example as Dam


def run(args):
    wp.config.kernel_cache_dir = str(Path(args.out).parent / 'warp-cache')
    wp.set_device(args.device)
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    stock = Dam.create_parser().parse_args([])
    stock.voxel_size = args.voxel
    stock.particles_per_cell = args.ppc
    stock.emit_lo = [-.04, -.04, 0.]
    stock.emit_hi = [0., .04, .06]
    stock.tank_extents = [.04, .04, .06]
    stock.wall_thickness = .01
    _, spacing = Dam._emit_water(builder, stock)
    Dam._add_tank(builder, stock)
    model = builder.finalize(device=args.device)
    model.set_gravity((0., 0., -10.))
    model.mpm.friction.fill_(0.)
    model.mpm.viscosity.fill_(0.)
    model.mpm.tensile_yield_ratio.fill_(args.tensile)
    model.mpm.dilatancy.fill_(args.dilatancy)
    config = SolverImplicitMPM.Config()
    config.voxel_size = args.voxel
    config.critical_fraction = args.critical
    config.max_iterations = args.iterations
    config.tolerance = args.tolerance
    config.strain_basis = args.strain
    config.collider_basis = args.collider
    config.warmstart_mode = 'particles'
    if args.graph:
        config.max_active_cell_count = 16384
    solver = SolverImplicitMPM(model, config)
    solver.setup_collider(collider_projection_threshold=[.25 * args.voxel])
    state = model.state()
    state.mpm.particle_Jp.fill_(1.)
    dt = 1. / (60 * args.substeps)
    solver.project_outside(state, state, dt)
    initial = state.particle_q.numpy()

    def step():
        solver.step(state, state, None, None, dt)
        solver.project_outside(state, state, dt)

    graph = None
    if args.graph:
        with wp.ScopedCapture() as capture:
            step()
        graph = capture.graph
    samples = []
    elapsed = []
    profile=cProfile.Profile()
    for frame in range(round(args.seconds * 60)):
        if args.profile and frame==10:
            profile.enable()
        wp.synchronize()
        start = time.perf_counter()
        for _ in range(args.substeps):
            if graph is None:
                step()
            else:
                wp.capture_launch(graph)
        wp.synchronize()
        elapsed.append((time.perf_counter() - start) * 1000)
        if (frame + 1) % 60 == 0:
            q = state.particle_q.numpy()
            samples.append(dict(step=(frame + 1) * args.substeps, time_s=(frame + 1)/60,
                height_p99_mm=float(np.percentile(q[:, 2], 99)*1000),
                height_p50_mm=float(np.median(q[:, 2])*1000),
                leakage_count=int(np.count_nonzero((np.abs(q[:, 0]) > .05) |
                    (np.abs(q[:, 1]) > .05) | (q[:, 2] < -.01))),
                occupied_volume_ml=float(len(np.unique(np.floor(q / spacing), axis=0))*spacing**3*1e6)))
    q = state.particle_q.numpy()
    if args.profile:
        profile.disable()
        with Path(args.out).with_suffix('.profile.txt').open('w') as stream:
            pstats.Stats(profile,stream=stream).sort_stats('cumulative').print_stats(35)
    solver.check_sparse_grid_rebuild_status()
    np.savez_compressed(str(Path(args.out).with_suffix('.npz')), initial=initial, final=q)
    result = dict(config=vars(args), particle_count=model.particle_count,
        nominal_volume_ml=float(model.particle_mass.numpy().sum()/1000*1e6),
        expected_level_mm=30., samples=samples,
        frame_ms=float(np.mean(elapsed[10:])), substep_ms=float(np.mean(elapsed[10:])/args.substeps),
        realtime_factor=float((1000/60)/np.mean(elapsed[10:])))
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seconds', type=float, default=4.)
    p.add_argument('--voxel', type=float, default=.005)
    p.add_argument('--ppc', type=int, default=2)
    p.add_argument('--substeps', type=int, default=2)
    p.add_argument('--critical', type=float, default=0.)
    p.add_argument('--dilatancy', type=float, default=0.)
    p.add_argument('--tensile', type=float, default=1.)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--tolerance', type=float, default=1e-3)
    p.add_argument('--strain', default='P0')
    p.add_argument('--collider', default='pic')
    p.add_argument('--graph', action='store_true')
    p.add_argument('--profile', action='store_true')
    run(p.parse_args())
