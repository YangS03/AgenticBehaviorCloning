"""Fit a rubber band, remove the fitting tools, and load the lid in its opening direction."""
import importlib.util
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

from _uipc_replay import REPLAYS, replay_bound, replay_spread

SCENE = Path(__file__).resolve().parents[2] / 'examples/soft-goods/elastic-loop/scene.json'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def clearance(nodes, center, half, rotation):
    # Distance to a solid is 1-Lipschitz. Subtract half a sample interval to bound each whole edge.
    edges = np.roll(nodes, -1, axis=0) - nodes
    count = int(np.ceil(np.linalg.norm(edges, axis=1).max() / .00005))
    samples = nodes[:, None] + edges[:, None] * np.linspace(0, 1, count + 1)[None, :, None]
    local = (samples.reshape(-1, 3) - center) @ rotation
    outside = np.maximum(abs(local) - half, 0.)
    return np.linalg.norm(outside, axis=1).min() - .000025


def self_gap(nodes):
    # Closest points on nonadjacent segments lie at an endpoint or on their two supporting lines.
    n = len(nodes)
    i, j = np.triu_indices(n, 2)
    keep = j - i < n - 1
    i, j = i[keep], j[keep]
    edges = np.roll(nodes, -1, axis=0) - nodes
    a, b, d = edges[i], edges[j], nodes[i] - nodes[j]
    def dot(x, y):
        return np.einsum('ij,ij->i', x, y)
    def distance(offset, edge):
        t = np.clip(-dot(offset, edge) / dot(edge, edge), 0, 1)
        return np.linalg.norm(offset + t[:, None] * edge, axis=1)
    result = np.minimum.reduce([distance(d, -b), distance(d+a, -b), distance(d, a), distance(d-b, a)])
    normal = np.cross(a, b)
    denom = dot(normal, normal)
    skew = denom > 1.e-28
    divisor = np.where(skew, denom, 1.)
    s = dot(np.cross(b, d), normal) / divisor
    t = dot(np.cross(a, d), normal) / divisor
    inside = skew & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    result[inside] = abs(dot(d, normal)[inside]) / np.sqrt(denom[inside])
    return result.min()


@unittest.skipUnless(DEVICE.startswith('cuda') and importlib.util.find_spec('uipc'), 'CUDA libuipc')
class BoxBandTest(unittest.TestCase):
    def test_fit_hold_and_replay(self):
        base = SceneConfig.from_dict(json.loads(SCENE.read_text()))
        cache = RunContext.create(task_id='box-band', candidate_commit='0'*40).cache
        control = compile_scene(replace(base, cloth_uipc=None), device=DEVICE, cache=cache, use_cuda_graph=False)
        try:
            control.step(base.control_hz // 10)
            self.assertGreater(control.state_0.body_q.numpy()[0, 2] - base.bodies[0].position[2], .015)
        finally:
            control.close()
        tensions = []
        for hz in (base.control_hz, 2 * base.control_hz):
            config = replace(base, control_hz=hz)
            e = compile_scene(config, device=DEVICE, cache=cache, use_cuda_graph=False)
            try:
                tensions.append(self.fit(e, config))
            finally:
                e.close()
        self.assertLess(abs(tensions[1] / tensions[0] - 1), .05)

    def fit(self, e, config):
        band = config.cloth_uipc.elastic_loops[0]
        lid, box = config.bodies[0], config.statics[0]
        load = float(np.prod(2 * np.array(lid.half_extents)) * lid.density * config.gravity)
        u = effect(e, 'cloth_uipc')
        e.scene_snapshots()
        initial = u.cloth_positions('band')
        e.drag_rigid('lid', lid.position, lid.quaternion)
        self.assertAlmostEqual(e.object_states()['band_tension_N'], 0., places=8)
        release = round(.55 * config.control_hz)
        min_object = min_self = np.inf
        max_open = 0.
        for frame in range(config.control_hz):
            if frame == release:
                e.release_rigid('lid')
            e.step()
            if frame + 1 == round(.28 * config.control_hz):
                commanded = band.young * np.pi * band.radius**2 * (band.stretch - 1)
                self.assertAlmostEqual(e.object_states()['band_tension_N'], commanded, delta=.02 * commanded)
            pose = e.state_0.body_q.numpy()[0]
            nodes = u.cloth_positions('band')[:-1]
            rot = Rotation.from_quat(pose[3:]).as_matrix()
            min_object = min(min_object, clearance(nodes, box.position, box.half_extents, np.eye(3)),
                             clearance(nodes, pose[:3], lid.half_extents, rot))
            min_self = min(min_self, self_gap(nodes))
            if frame >= release:
                # Largest separation of any bottom corner from the box top.
                open_gap = pose[2] - lid.position[2] + np.dot(abs(rot[2, :2]), lid.half_extents[:2])
                max_open = max(max_open, open_gap + (1 - rot[2, 2]) * lid.half_extents[2])
        tension = e.object_states()['band_tension_N']
        self.assertLess(abs(nodes[:, 1].mean()), .005)
        self.assertGreater(tension, 0.)
        self.assertGreaterEqual(min_object, band.radius)
        self.assertGreaterEqual(min_self, 2 * band.radius)
        self.assertLess(max_open, .0002)
        self.assertGreater(-u.wrench[0, 2], load)
        # Cut the band at the two vertical spans through the middle of the lid interface.
        rest = np.array(band.nodes)
        next_nodes = np.roll(nodes, -1, axis=0)
        crosses = (nodes[:, 2] < .172) != (next_nodes[:, 2] < .172)
        rest_lengths = np.linalg.norm(np.roll(rest, -1, axis=0) - rest, axis=1) / band.stretch
        current_lengths = np.linalg.norm(next_nodes - nodes, axis=1)
        strain = current_lengths / rest_lengths - 1
        force = band.young * np.pi * band.radius**2
        self.assertAlmostEqual(tension, force * np.average(strain, weights=rest_lengths), places=8)
        vertical = abs(next_nodes[crosses, 2] - nodes[crosses, 2]) / current_lengths[crosses]
        reaction = force * np.dot(strain[crosses], vertical)
        self.assertAlmostEqual(-u.wrench[0, 2], reaction, delta=.12 * reaction)
        print(f'BOX_BAND hz={config.control_hz} T={tension:.6f} lid_N={-u.wrench[0,2]:.6f} '
              f'cut_N={reaction:.6f} load={load:.6f} gap={max_open:.8f} clearance={min_object:.8f} self={min_self:.8f}', flush=True)
        goal = Goal.parse(dict(kind='object_state', subject=band.tension_key, lower=load / 2))
        goal.bind(config)
        self.assertTrue(GoalEvaluator(goal)(e.snapshot()).success)
        # Lift against the band and checkpoint its free recoil after the actuator detaches.
        raised = (lid.position[0], lid.position[1], lid.position[2] + .015)
        e.drag_rigid('lid', raised, lid.quaternion)
        e.step(round(.08 * config.control_hz))
        e.release_rigid('lid')
        saved = u.cloth_positions('band')
        point = e.capture_checkpoint()
        e.step(4)
        expected = u.cloth_positions('band')
        self.assertGreater(np.linalg.norm(expected - saved, axis=1).max(), .0001)
        # The restore is exact; the replay is compared with libuipc's replay noise of the same checkpoint (_uipc_replay).
        replays = []
        for _ in range(REPLAYS):
            e.restore_checkpoint(point)
            np.testing.assert_array_equal(u.cloth_positions('band'), saved)
            e.step(4)
            replays.append(u.cloth_positions('band'))
        error, noise = replay_spread(expected, replays)
        self.assertLessEqual(error, replay_bound(noise))
        print(f'BAND_REPLAY error={error:.3e} noise={noise:.3e} motion={np.abs(expected - saved).max():.3e}', flush=True)
        e.reset()
        np.testing.assert_allclose(u.cloth_positions('band'), initial, atol=1e-8)
        return tension
