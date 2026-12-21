# SPDX-License-Identifier: Apache-2.0
"""Photoreal validation set: the same states and camera poses rendered by the training path (batched Newton
SensorCamera with render randomisation) and by a single-world renderer (Nyx by default).

    draw   <task.json> <cache> <out> --worlds 64 [--settle 20] [--seed 0]
        N randomised worlds (rig.build): saves out/states.npz (body_q per world; per camera the world-from-optical
        pose (OpenCV axes), pinhole calibration and size) and out/train-<camera>/<world>.png (what the policy sees)
    render <task.json> <cache> <out> [--renderer nyx_fast]
        renders every saved state single-world into out/<renderer>-<camera>/<world>.png

The single-world renderer uses the scene's own materials (no colour/texture/lighting draws) and no image-space
sensor model: it is the photoreal held-out appearance at the training states and viewpoints. Further states (teacher
rollouts) fit the same states.npz layout.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

OPTICAL = np.diag([1., -1., -1., 1.])  # Newton camera axes (right, up, back) -> OpenCV optical (right, down, forward)


def draw(a):
    import torch
    from ars.world.render.cameras import pose_matrix
    from rig import build, reset_all
    fleet, cameras = build(a.task, a.worlds, a.cache, dr=True, seed=a.seed)
    e = fleet.execution
    e.step(a.settle)
    reset_all(fleet, cameras)
    images = cameras.capture()
    saved = dict(body_q=e.observe_tensors()['body_q'].cpu().numpy())
    for camera_id, camera in cameras.cameras.items():
        views = camera.views.cpu().numpy()
        saved[f'{camera_id}.world_from_optical'] = np.stack([pose_matrix(v[:3], v[3:]) @ OPTICAL for v in views])
        saved[f'{camera_id}.calibration'] = camera.calibration.cpu().numpy()
        saved[f'{camera_id}.size'] = np.array([camera.width, camera.height])
        folder = a.out / f'train-{camera_id}'
        folder.mkdir(parents=True, exist_ok=True)
        for w, image in enumerate(images[f'camera.{camera_id}.rgb'].cpu().numpy()):
            Image.fromarray(image).save(folder / f'{w:05d}.png')
    np.savez(a.out / 'states.npz', **saved)
    (a.out / 'draw.json').write_text(json.dumps(dict(worlds=a.worlds, seed=a.seed, settle=a.settle) | cameras.stats()))
    cameras.close()
    fleet.close()
    torch.cuda.empty_cache()


def _views(saved, camera_ids, w, options):
    views = []
    for camera_id in camera_ids:
        width, height = (int(v) for v in saved[f'{camera_id}.size'])
        views.append(dict(width=width, height=height, options=options,
                          intrinsics=dict(zip(('fx', 'fy', 'cx', 'cy'), saved[f'{camera_id}.calibration'][w].tolist())),
                          world_from_optical=saved[f'{camera_id}.world_from_optical'][w].tolist()))
    return views


def render(a):
    """Every camera of a state in one render call. Nyx rebuilds its scene when the views' sizes or intrinsics change,
    and a second build in one process is not safe, so each distinct set of intrinsics renders in its own process."""
    import subprocess
    import sys
    saved = np.load(a.out / 'states.npz')
    camera_ids = sorted(k.split('.')[0] for k in saved.files if k.endswith('.size'))
    if a.frames is None:
        groups = {}
        for w in range(len(saved['body_q'])):
            key = tuple(tuple(saved[f'{c}.calibration'][w].round(4).tolist()) for c in camera_ids)
            groups.setdefault(key, []).append(w)
        for frames in groups.values():
            subprocess.run([sys.executable, __file__, 'render', a.task, a.cache, str(a.out), '--renderer', a.renderer,
                            '--frames', ','.join(map(str, frames))], check=True)
        return
    from ars.base.tasks.definition import load_task
    from ars.world.render.contract import pinhole_view
    from ars.world.render.registry import RENDERERS
    from ars.world.scene.compiler import compile_scene
    e = compile_scene(load_task(Path(a.task)).scene, device='cuda:0', cache=Path(a.cache), use_cuda_graph=False)
    reason = RENDERERS[a.renderer].availability(e)
    if reason:
        raise SystemExit(f'{a.renderer} unavailable: {reason}')
    backend = RENDERERS[a.renderer].create(e, a.out / f'work-{a.renderer}')
    options = {option.name: option.default for option in RENDERERS[a.renderer].options}
    try:
        for camera_id in camera_ids:
            (a.out / f'{a.renderer}-{camera_id}').mkdir(parents=True, exist_ok=True)
        for w in (int(v) for v in a.frames.split(',')):
            e.state_0.body_q.assign(saved['body_q'][w].astype(np.float32))
            views = [pinhole_view(v) for v in _views(saved, camera_ids, w, options)]
            frames = backend.finish(backend.render(e.state_0, views, frozenset({'color'})))
            for camera_id, frame in zip(camera_ids, frames):
                color = frame['color']
                color = color.cpu().numpy() if hasattr(color, 'cpu') else np.asarray(color)
                Image.fromarray(color[..., :3].astype(np.uint8)).save(a.out / f'{a.renderer}-{camera_id}/{w:05d}.png')
    finally:
        backend.close()
        e.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('draw', 'render'))
    p.add_argument('task'), p.add_argument('cache'), p.add_argument('out', type=Path)
    p.add_argument('--worlds', type=int, default=64)
    p.add_argument('--settle', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--renderer', default='nyx_fast')
    p.add_argument('--frames', help='comma-separated state indices (internal: one process per intrinsics set)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (draw if a.step == 'draw' else render)(a)


if __name__ == '__main__':
    main()
