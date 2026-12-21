"""LiDAR cost vs the physics step of the same scene, batched over worlds (bench.json + a table on stdout).

python examples/sensing-render/lidar-demo/bench.py --out <dir outside the repo> [--worlds 1 1024 4096] [--scenes simple cluttered]

Scenes (per world): `simple` = ground, a wall and 4 free boxes; `cluttered` = a 10 x 7 m room, a table, 4 static
mesh obstacles (UV spheres, 2k triangles each) and 32 free boxes/spheres/capsules. Physics: Newton SolverMuJoCo
(MuJoCo-Warp), one 50 Hz control step = 4 substeps of 5 ms, replayed from a CUDA graph. LiDAR: every pack in
content/robots/sensors that has a lidar stream, with its own beam_samples, with 1 sub-ray per beam and (multi-line
spinning) every 4th column with 1 sub-ray; each as a static sensor (fewest slices that fit the trace budget) and a
moving one (16 slices, rolling-sweep distortion); outputs range + reflectivity, replayed from a CUDA graph. Times are means over --repeats replays after a warm-up.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SENSORS = ROOT / 'content/robots/sensors'
PACKS = ('velodyne-vlp-16', 'livox-mid-360', 'hokuyo-ust-10lx')


def world_builder(kind):
    import newton
    import warp as wp
    b = newton.ModelBuilder()
    rng = np.random.default_rng(0)
    if kind == 'simple':
        b.add_shape_box(-1, xform=wp.transform((5.2, 0., 1.), wp.quat_identity()), hx=.2, hy=3., hz=1.)
        for i in range(4):
            body = b.add_body(xform=wp.transform((1.5 + i, .8 * (i % 2) - .4, .2), wp.quat_identity()))
            b.add_shape_box(body, hx=.15, hy=.15, hz=.15)
        return b
    for half, pos in [((5., .1, 1.5), (0., 3.6, 1.5)), ((5., .1, 1.5), (0., -3.6, 1.5)), ((.1, 3.5, 1.5), (5.1, 0., 1.5)),
                      ((.1, 3.5, 1.5), (-5.1, 0., 1.5)), ((.8, .45, .38), (2.2, -1., .38))]:
        b.add_shape_box(-1, xform=wp.transform(pos, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2])
    sphere = newton.Mesh.create_sphere(.4, num_latitudes=32, num_longitudes=32, compute_uvs=False)
    for pos in [(-3., 2., .4), (3., 2.5, .4), (-2.5, -2.5, .4), (0., 2.8, .4)]:
        b.add_shape_mesh(-1, xform=wp.transform(pos, wp.quat_identity()), mesh=sphere)
    for i in range(32):
        x, y = rng.uniform(-4.5, 4.5), rng.uniform(-3., 3.)
        if abs(x) < 1. and abs(y) < 1.:
            x += 2.
        body = b.add_body(xform=wp.transform((x, y, .3), wp.quat_identity()))
        [lambda: b.add_shape_box(body, hx=.1, hy=.12, hz=.1), lambda: b.add_shape_sphere(body, radius=.1),
         lambda: b.add_shape_capsule(body, radius=.06, half_height=.12)][i % 3]()
    return b


def build(kind, worlds):
    import newton
    builder = newton.ModelBuilder()
    world = world_builder(kind)
    for _ in range(worlds):
        builder.add_world(world)
    builder.add_ground_plane()
    return builder.finalize('cuda:0')


def timed(fn, repeats):
    import warp as wp
    fn()
    wp.synchronize_device('cuda:0')
    t = time.perf_counter()
    for _ in range(repeats):
        fn()
    wp.synchronize_device('cuda:0')
    return (time.perf_counter() - t) / repeats * 1e3


def graph(fn):
    import warp as wp
    fn()  # compile and allocate outside the capture
    with wp.ScopedCapture(device='cuda:0') as capture:
        fn()
    return lambda: wp.capture_launch(capture.graph)


def physics_ms(model, repeats):
    import newton
    contacts = 24 if model.body_count // model.world_count <= 4 else 128  # per world: no overflow in either scene
    solver = newton.solvers.SolverMuJoCo(model, nconmax=contacts, njmax=4 * contacts)
    s0, s1, control = model.state(), model.state(), model.control()

    def step():
        nonlocal s0, s1
        for _ in range(4):
            solver.step(s0, s1, control, None, .005)
            s0, s1 = s1, s0
    return timed(graph(step), repeats), s0


def lidar_rows(model, state, worlds, repeats, packs=PACKS):
    import warp as wp
    from ars.base.contracts.robots.lidar import lidar_model
    from ars.world.render.newton_warp.lidar import NewtonLidar
    start = wp.array(np.tile([0., 0., .6, 0., 0., 0., 1.], (worlds, 1)).astype(np.float32), dtype=wp.transformf, device='cuda:0')
    end = wp.array(np.tile([.1, 0., .6, 0., 0., 0., 1.], (worlds, 1)).astype(np.float32), dtype=wp.transformf, device='cuda:0')
    for pack in packs:
        scan, measurement = lidar_model(json.loads((SENSORS / pack / 'sensor.json').read_text(encoding='utf-8')), 'lidar')
        variants = [(int(measurement['beam_samples']), 1), (1, 1)]
        if scan['kind'] == 'spinning' and len(scan['elevations_deg']) > 1:
            variants.append((1, 4))  # RL budget: every 4th column (0.8 deg azimuth on the VLP-16), one ray per beam
        for samples, decimate in dict.fromkeys(variants):
            scan_used = dict(scan, columns=int(scan['columns']) // decimate)
            for moving in (False, True):
                lidar = NewtonLidar(model, scan_used, dict(measurement, beam_samples=samples), worlds=worlds,
                                    slices=16 if moving else 1, outputs=('range', 'reflectivity'))
                fn = (lambda: lidar.scan(state, start, end)) if moving else (lambda: lidar.scan(state, start))
                eager = timed(fn, max(3, repeats // 4))
                ms = timed(graph(fn), repeats)
                rays = worlds * lidar.beams * lidar.samples
                yield {'pack': pack + (f' cols/{decimate}' if decimate > 1 else ''), 'beams': lidar.beams, 'samples': lidar.samples, 'moving': moving, 'slices': lidar.slices,
                       'ms': ms, 'ms_eager': eager, 'rays_per_s': rays / ms * 1e3, 'mib': lidar.nbytes / 2 ** 20,
                       'hz': 1. / lidar.pattern['period']}
                del lidar, fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--worlds', type=int, nargs='+', default=[1, 1024, 4096])
    parser.add_argument('--scenes', nargs='+', default=['simple', 'cluttered'])
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--packs', nargs='+', default=list(PACKS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    import warp as wp
    report = {'device': torch.cuda.get_device_name(0), 'warp': wp.__version__, 'control_hz': 50, 'rows': []}
    print('| scene | worlds | physics ms/step | pack | sub-rays | sensor | slices | ms/scan | eager ms | Grays/s | MiB | scan / step | at pack Hz per 50 Hz step |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for kind in args.scenes:
        for worlds in args.worlds:
            try:
                model = build(kind, worlds)
                step_ms, state = physics_ms(model, args.repeats)
                for row in lidar_rows(model, state, worlds, args.repeats, args.packs):
                    row.update(scene=kind, worlds=worlds, physics_ms=step_ms, ratio=row['ms'] / step_ms,
                               amortised=row['ms'] * row['hz'] / 50. / step_ms)
                    report['rows'].append(row)
                    print(f"| {kind} | {worlds} | {step_ms:.2f} | {row['pack']} | {row['samples']} | "
                          f"{'moving' if row['moving'] else 'static'} | {row['slices']} | {row['ms']:.2f} | {row['ms_eager']:.2f} | "
                          f"{row['rays_per_s'] / 1e9:.2f} | {row['mib']:.0f} | {row['ratio']:.0%} | {row['amortised']:.0%} |", flush=True)
            except Exception as exc:  # report and continue with the next size (e.g. out of memory)
                report['rows'].append({'scene': kind, 'worlds': worlds, 'error': f'{type(exc).__name__}: {exc}'[:500]})
                print(f'| {kind} | {worlds} | failed: {type(exc).__name__}: {str(exc)[:200]} |', flush=True)
            finally:
                model = state = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
    (args.out / 'bench.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
