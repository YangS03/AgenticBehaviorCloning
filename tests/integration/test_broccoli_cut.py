"""Actuated strokes detach complete florets, which fall onto rigid supports."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.physics.effects.common.cutting.geometry import surface
from ars.world.render.scene import render_scene
from ars.world.scene.compiler import compile_scene

EXAMPLE = Path(__file__).resolve().parents[2]/'examples/articulated/special-objects/broccoli-cut'
spec = importlib.util.spec_from_file_location('broccoli_demo', EXAMPLE/'demo.py')
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class BroccoliCut(unittest.TestCase):
    def exercise(self, mode, depth=None, target=4):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            e = compile_scene(demo.build(out, mode), device='cpu', use_cuda_graph=False,
                              cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp)), checkpoints='boundaries')
            self.addCleanup(e.close)
            original = e.geometry.parts['broccoli']
            self.assertTrue(original.mesh.is_volume)
            self.assertEqual(original.mesh.body_count, 1)
            mass = e.model.body_mass.numpy()[e.ids['broccoli']]
            peak = 0.
            step = type(e.solver).step

            def measured(solver, *args, **kwargs):
                nonlocal peak
                result = step(solver, *args, **kwargs)
                peak = max(peak, -min(solver.mj_data.contact.dist, default=0.))
                return result

            previous = {}
            heads = [[.054,0,.084], [0,.054,.087], [-.054,0,.084], [0,-.054,.081]]
            finished, detached = {}, {}
            heights, dropped = {}, {}
            outlines = {}
            frame = midway = later = None
            commands = []

            def observe(ex):
                nonlocal frame, midway, later
                if mode != 'crosswise':
                    return
                parts = ex.geometry.parts
                stalk = max(parts.values(), key=lambda p: p.mesh.volume)
                if frame is None:
                    if not stalk.kerfs:
                        return
                    frame = stalk.kerfs[0]
                    # Intersect the original triangles independently of the kerf's coverage mask.
                    section = original.mesh.section(plane_normal=frame.axes[2], plane_origin=frame.origin)
                    for loop in section.discrete:
                        head = np.argmin(np.linalg.norm(np.asarray(heads)[:, :2]-loop[:-1,:2].mean(0), axis=1))
                        outlines.setdefault(int(head), []).append(frame.project(loop)[:, :2])
                    for h in outlines:
                        outlines[h] = np.vstack(outlines[h])
                    self.assertEqual(len(outlines), 4)
                edge = next(edge for _, p, edge, *_ in ex._edges(ex.cut_bodies.poses()) if p is stalk)
                left, right = frame.project(edge)[:, :2]
                for h, loop in outlines.items():
                    fraction = (loop[:,0]-left[0])/(right[0]-left[0])
                    edge_y = left[1]+fraction*(right[1]-left[1])
                    if np.all((fraction >= 0) & (fraction <= 1) & (loop[:,1] <= edge_y)):
                        finished.setdefault(h, ex.step_count)
                if len(parts)-1 != len(detached):
                    for p in parts.values():
                        if p is not stalk:
                            for h, point in enumerate(heads):
                                if len(p.shape.ray_cast(point, np.asarray(point)+[.001,.002,.2])) % 2:
                                    detached.setdefault(h, ex.step_count)
                                    if p.name not in heights:
                                        pose = ex.cut_bodies.poses()[ex.ids[p.name]]
                                        z = pose[2]+Rotation.from_quat(pose[3:]).apply(p.mesh.center_mass)[2]
                                        heights[p.name] = (h, z)
                for name, (h, start_z) in heights.items():
                    if h not in dropped:
                        pose = ex.cut_bodies.poses()[ex.ids[name]]
                        z = pose[2]+Rotation.from_quat(pose[3:]).apply(parts[name].mesh.center_mass)[2]
                        if start_z-z >= .005:
                            dropped[h] = ex.step_count
                self.assertEqual(detached, finished, ex.step_count)
                if depth is None and later is None:
                    if midway is not None:
                        commands.append(ex.control.mujoco.ctrl.numpy().ravel().copy())
                        if len(parts) == 4:
                            later = ex.capture_checkpoint()
                    elif len(parts) == 2 and stalk.kerfs:
                        k = stalk.kerfs[0]
                        if 0 < k.remaining.area() < .98*k.section.area():
                            midway = ex.capture_checkpoint()

            with patch.object(type(e.solver), 'step', measured):
                for i in demo.strokes(e, mode, observe, depth):
                    parts = e.geometry.parts
                    event = e.geometry.history[-1]
                    if mode == 'stems':
                        halves = (original.shape if i == 0 else parent.shape).split_by_plane(
                            event['normal'], event['offset'])
                        expected = sum(len(surface(side).split(only_watertight=False)) for side in halves)
                        self.assertEqual(len(event['children']), expected)
                        self.assertEqual(len(e.geometry.history), i+1)
                    else:
                        self.assertEqual(len(set(detached.values())), target)
                        self.assertEqual(len(e.geometry.history), target)
                    self.assertEqual(len(parts), target+1 if mode == 'crosswise' else i+2)
                    self.assertEqual(len({e.ids[n] for n in parts}), len(parts))
                    for name, before in previous.items():
                        if name != event['parent']:
                            self.assertIs(parts[name], before)
                    drawn = render_scene(e.execution).visual_shapes()
                    for name in parts:
                        labels = [shape.label for shape in drawn if shape.body == e.ids[name]]
                        self.assertIn('broccoli', labels)
                        self.assertNotIn(name+'/collision', labels)
                    previous = parts.copy()
                    parent = max(parts.values(), key=lambda p: p.mesh.volume)
                    free_heads = []
                    for p in parts.values():
                        contents = [j for j, h in enumerate(heads)
                                    if len(p.shape.ray_cast(h, np.asarray(h)+[.001,.002,.2])) % 2]
                        if p is not parent:
                            self.assertEqual(len(contents), 1)
                            free_heads.extend(contents)
                        self.assertTrue(p.mesh.is_volume and p.mesh.body_count == 1 and p.hulls)
                    self.assertEqual(len(set(free_heads)), len(parts)-1)
                    np.testing.assert_allclose(sum(float(e.model.body_mass.numpy()[e.ids[n]]) for n in parts),
                                               mass, rtol=2e-7)
            ids = [e.ids[n] for n in parts]
            speed = np.linalg.norm(e.state_0.body_qd.numpy()[ids, :3], axis=1)
            self.assertLess(max(speed), .005)
            drops = []
            contact = {s['body'] for c in e.cut_bodies.contacts() if c['force_normal_N'] > 0 for s in c['shapes']}
            for n,p in parts.items():
                self.assertIn(n, contact)
                if p is not parent:
                    pose = e.state_0.body_q.numpy()[e.ids[n]]
                    z = pose[2]+Rotation.from_quat(pose[3:]).apply(p.mesh.center_mass)[2]
                    drops.append(original.spec.position[2]+p.mesh.center_mass[2]-z)
            self.assertGreater(min(drops), .015)
            print(mode, 'peak_mm', peak*1000, 'min_drop_mm', min(drops)*1000,
                  'max_speed_m_s', max(speed), 'mass_kg', mass, flush=True)
            self.assertLessEqual(peak, .001)
            e.scene_snapshots()
            point = e.capture_checkpoint()
            q, v = e.state_0.body_q.numpy(), e.state_0.body_qd.numpy()
            history = list(e.geometry.history)
            e.reset()
            e.restore_checkpoint(point)
            self.assertEqual(list(e.geometry.parts), list(parts))
            self.assertEqual(e.geometry.history, history)
            np.testing.assert_array_equal(e.state_0.body_q.numpy(), q)
            np.testing.assert_array_equal(e.state_0.body_qd.numpy(), v)
            e.step()
            if mode == 'crosswise':
                print('detach steps by floret', sorted(detached.items(), key=lambda row: row[1]), flush=True)
                if depth is None:
                    order = sorted(detached, key=detached.get)
                    for h, following in zip(order, order[1:]):
                        self.assertLess(dropped[h], detached[following])
                    print('5 mm fall steps', [dropped[h] for h in order],
                          'checkpoint steps', midway.step, later.step, flush=True)
                    self.assertIsNotNone(later)
                    e.restore_checkpoint(midway)
                    for turn, feed in commands:
                        e.robots.set_actuator_controls('prep', dict(turn=float(turn), feed=float(feed)))
                        e.step()
                    actual = e.capture_checkpoint()
                    self.assertEqual(actual.step, later.step)
                    self.assertEqual(actual.identity, later.identity)
                    self.assertEqual([f.name for f in actual.fields], [f.name for f in later.fields])
                    for a, b in zip(actual.fields, later.fields, strict=True):
                        self.assertTrue(a == b, a.name)

    def test_stems(self):
        self.exercise('stems')

    def test_one_branch_in_crosswise_plane(self):
        self.exercise('crosswise', depth=-.050, target=1)

    def test_stop_after_two_stems(self):
        self.exercise('crosswise', depth=-.076, target=2)

    def test_crosswise(self):
        self.exercise('crosswise')
