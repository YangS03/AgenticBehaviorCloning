"""Finite circular outlet and axisymmetric column on the scene's ground plane."""
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).with_name('scene.json')
SPACING = .0025
COLUMN_RADIUS = .0745
COLUMN_HEIGHT = .075
POUR_FRAMES = 90


def column_layers():
    side = 60
    xy = (np.indices((side, side)).reshape(2, -1).T - (side - 1) / 2) * SPACING
    xy = xy[np.linalg.norm(xy, axis=1) < COLUMN_RADIUS]
    rng = np.random.default_rng(42)
    points = []
    for i in range(round(COLUMN_HEIGHT / SPACING)):
        angle = i * 2.4
        disk = xy @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        height = (i + .5) * SPACING
        layer = np.column_stack((disk, np.full(len(disk), height)))
        points.append(layer + rng.uniform(-.05, .05, layer.shape) * SPACING)
    return np.asarray(points, dtype=np.float32)


def build(name, substeps, column=False):
    config, _ = load_project(SCENE)
    entity, = config.particles
    fill = entity.fill
    if column:
        points = column_layers()
        fill = replace(fill, emitter=None, region=((-0.08, -0.08, .005), (.08, .08, .09)),
                       volume_ml=points.shape[0] * points.shape[1] * SPACING**3 * 1e6)
        config = replace(config, particle_options=replace(config.particle_options, max_particles=90000))
    config = replace(config, particles=(replace(entity, material=name, fill=fill),), substeps=substeps)
    sim = compile_scene(config, device=os.environ.get('ARS_TEST_DEVICE', 'cuda:0'), use_cuda_graph=True,
                        checkpoints='boundaries', cache=Path(os.environ['ARS_CACHE_ROOT']))
    if column:
        sim.state_0.particle_q.assign(points.reshape(-1, 3))
        sim.state_0.particle_qd.zero_()
    return sim


def readout(sim):
    angle = sim.snapshot()['particle_regions']['sample']['heap_angle_deg']
    speed = np.linalg.norm(sim.state_0.particle_qd.numpy(), axis=1)
    return angle, float(np.percentile(speed, 95))


def column_runout(positions):
    xy = positions[:, :2]
    radius = np.linalg.norm(xy, axis=1)
    sectors = ((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) * 4 / np.pi).astype(int) % 8
    front = np.median([radius[sectors == i].max() for i in range(8)]) + SPACING / 2
    return float(front / COLUMN_RADIUS - 1)


if __name__ == '__main__':
    sim = build('rice_repose', 16)
    try:
        sim.step(POUR_FRAMES)
        sim.step(150)
        print('Heap angle (degrees), P95 speed (m/s)', readout(sim))
    finally:
        sim.close()
