"""LiDAR demo: three sensor packs in a small room, ideal rays vs the measurement model (lidar_demo.png, report.json).

python examples/sensing-render/lidar-demo/run.py --out <dir outside the repo> [--device cuda:0]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SENSORS = ROOT / 'content/robots/sensors'
# (label, size or radius, position, sRGB colour): a 10 x 7 m room, furniture, a dark cabinet and a thin pole.
BOXES = [('floor', (5., 3.5, .05), (0., 0., -.05), (.55, .55, .5)),
         ('wall_n', (5., .1, 1.5), (0., 3.6, 1.5), (.8, .8, .75)), ('wall_s', (5., .1, 1.5), (0., -3.6, 1.5), (.8, .8, .75)),
         ('wall_e', (.1, 3.5, 1.5), (5.1, 0., 1.5), (.8, .8, .75)), ('wall_w', (.1, 3.5, 1.5), (-5.1, 0., 1.5), (.8, .8, .75)),
         ('table', (.8, .45, .38), (2.2, -1., .38), (.6, .45, .3)), ('dark_cabinet', (.3, 1., .9), (-3.2, 1.8, .9), (.04, .04, .04)),
         ('crate', (.3, .3, .3), (1.5, 1.6, .3), (.9, .9, .9))]
DARK = [b[0] for b in BOXES].index('dark_cabinet')
POLE = ('pole', .02, 1.2, (0.9, 0.2, 1.2), (.7, .7, .7))
SPHERE = ('ball', .35, (-1.8, -1.6, .35), (.8, .2, .2))


def build(device):
    import newton
    import warp as wp
    b = newton.ModelBuilder()
    colours = []
    for _, half, pos, colour in BOXES:
        b.add_shape_box(-1, xform=wp.transform(pos, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2])
        colours.append(colour)
    _, radius, half, pos, colour = POLE
    b.add_shape_cylinder(-1, xform=wp.transform(pos, wp.quat_identity()), radius=radius, half_height=half)
    colours.append(colour)
    _, radius, pos, colour = SPHERE
    b.add_shape_sphere(-1, xform=wp.transform(pos, wp.quat_identity()), radius=radius)
    colours.append(colour)
    model = b.finalize(device)
    model.shape_color.assign(np.asarray(colours, np.float32))
    return model, model.state()


def lidar(model, name, **kwargs):
    from ars.world.render.newton_warp.lidar import NewtonLidar
    spec = json.loads((SENSORS / name / 'sensor.json').read_text(encoding='utf-8'))
    return NewtonLidar.from_pack(model, spec, 'lidar', **kwargs)


def numpy(out, key, valid_key='range'):
    valid = (out[valid_key][0] > 0).cpu().numpy()
    return out[key][0].cpu().numpy(), valid


def clone(out):
    return {k: v.clone() for k, v in out.items()}


def dark(out):
    """Beams whose ideal ray hits the dark cabinet (shape index 6, linear albedo ~0.003) and how many of them return."""
    on = out['shape'][0] == DARK
    return {'dark_cabinet_beams': int(on.sum()), 'dark_cabinet_returns': int((on & (out['range'][0] > 0)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model, state = build(args.device)
    origin = torch.tensor([[0., 0., .6, 0., 0., 0., 1.]], device=args.device)
    report = {}

    vlp = lidar(model, 'velodyne-vlp-16')
    real = clone(vlp.scan(state, origin))  # outputs are reused buffers: keep a copy
    ideal_points = vlp.direction[None] * real['range_ideal'][..., None]
    real['points'] = vlp.points(real)
    moving_end = origin.clone()
    moving_end[0, 0] = .5  # 5 m/s along +x during the 100 ms sweep
    moved = clone(vlp.scan(state, origin, moving_end))
    moved['points'] = vlp.points(moved)
    hit = real['range_ideal'][0] > 0
    error = (real['range'][0] - real['range_ideal'][0])[hit & (real['range'][0] > 0)]
    report['velodyne-vlp-16'] = {'beams': int(hit.numel()), 'ideal_hits': int(hit.sum()), 'returns': int((real['range'][0] > 0).sum()),
                                 'range_error_median_abs_m': float(error.abs().median()),
                                 'range_error_p99_abs_m': float(error.abs().quantile(.99)), **dark(real)}

    mid = lidar(model, 'livox-mid-360')
    frames = []
    for _ in range(10):  # the frame counter advances by one per scan: each frame fires elsewhere
        frames.append(clone(mid.scan(state, origin)))
        frames[-1]['points'] = mid.points(frames[-1])
    report['livox-mid-360'] = {'points_per_frame': int(frames[0]['range'].shape[1]),
                               'returns_frame0': int((frames[0]['range'][0] > 0).sum()), **dark(frames[0])}

    ust = lidar(model, 'hokuyo-ust-10lx')
    plane = torch.tensor([[0., 0., .3, 0., 0., 0., 1.]], device=args.device)
    ust_out = clone(ust.scan(state, plane))
    ust_out['points'] = ust.points(ust_out)
    report['hokuyo-ust-10lx'] = {'beams': int(ust_out['range'].shape[1]), 'ideal_hits': int((ust_out['range_ideal'][0] > 0).sum()),
                                 'returns': int((ust_out['range'][0] > 0).sum()), **dark(ust_out)}

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    def top(ax, points, valid, title, colour=None, size=.4):
        p = points[valid]
        c = p[:, 2] if colour is None else colour[valid]
        ax.scatter(p[:, 0], p[:, 1], c=c, s=size, cmap='viridis', vmin=-.8, vmax=2.2)
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(-5.5, 5.5)
        ax.set_ylim(-4, 4)

    ideal_np = ideal_points[0].cpu().numpy()
    top(axes[0, 0], ideal_np, hit.cpu().numpy(), 'VLP-16 ideal rays (range_ideal), colour = z')
    points, valid = numpy(real, 'points')
    top(axes[0, 1], points, valid, f"VLP-16 model: noise, mixed points at edges ({report['velodyne-vlp-16']['returns']} of "
        f"{report['velodyne-vlp-16']['ideal_hits']} hits)")
    points_m, valid_m = numpy(moved, 'points')
    ax = axes[0, 2]
    ax.scatter(points[valid][:, 0], points[valid][:, 1], s=.4, c='0.6', label='static')
    ax.scatter(points_m[valid_m][:, 0], points_m[valid_m][:, 1], s=.4, c='tab:red', label='raw, sensor moving +x at 5 m/s')
    ax.set_title('VLP-16 rolling sweep: raw points in the sensor frame at each fire time')
    ax.set_aspect('equal'), ax.set_xlim(-5.5, 5.5), ax.set_ylim(-4, 4), ax.legend(markerscale=10, loc='lower left')
    p0, v0 = numpy(frames[0], 'points')
    top(axes[1, 0], p0, v0, 'Mid-360 model, one 100 ms frame')
    stacked = np.concatenate([numpy(f, 'points')[0][numpy(f, 'points')[1]] for f in frames])
    top(axes[1, 1], stacked, np.ones(len(stacked), bool), 'Mid-360 model, 10 frames integrated (non-repetitive)', size=.1)
    ax = axes[1, 2]
    pi = (ust.direction[None] * ust_out['range_ideal'][..., None])[0].cpu().numpy()
    vi = (ust_out['range_ideal'][0] > 0).cpu().numpy()
    pr, vr = numpy(ust_out, 'points')
    ax.scatter(pi[vi][:, 0], pi[vi][:, 1], s=2, c='0.6', label='ideal')
    ax.scatter(pr[vr][:, 0], pr[vr][:, 1], s=2, c='tab:blue', label='model')
    ax.set_title('UST-10LX at 0.3 m: 270 deg sector (rear 90 deg blind), ideal vs model')
    ax.set_aspect('equal'), ax.set_xlim(-5.5, 5.5), ax.set_ylim(-4, 4), ax.legend(markerscale=5, loc='lower left')
    for a in axes.flat:
        a.set_xlabel('x (m)'), a.set_ylabel('y (m)')
    fig.tight_layout()
    fig.savefig(args.out / 'lidar_demo.png', dpi=110)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
