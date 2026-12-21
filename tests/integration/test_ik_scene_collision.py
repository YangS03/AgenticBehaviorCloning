"""Franka fixture (mount at the origin) plus one static box moved live between cases: far away (clean), around the target
TCP (the solution penetrates it) and around the TCP halfway along the joint-space line (only the path penetrates it)."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import StaticShape
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40
FAR = [-.6, .6, .05]


class IkSceneCollision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        if device == 'cpu':
            wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='ik-scene-collision', candidate_commit=HEAD, repository=ROOT)
        config = load_project(ROOT / 'tests/fixtures/franka-panda.json')[0]
        config = replace(config, statics=(StaticShape(name='block', kind='box', position=FAR, half_extents=(.04, .04, .04)),))
        cls.e = compile_scene(config, device=device, use_cuda_graph=False, cache=ctx.cache)
        cls.d = descriptors(cls.e)[0]
        cls.solver = TcpSolver(cls.e, cls.d['instance'])
        home = pose(cls.e, cls.d)
        cls.target = [home[0] - .1, home[1] + .3, home[2] - .2, *home[3:]]

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def solve(self, block):
        self.e.set_static_position('block', [float(v) for v in block])
        return self.solver.solve(self.target)

    def codes(self, solved):
        return {w['code'] for w in solved['warnings']}

    def test_clean_target_reports_no_scene_collision(self):
        solved = self.solve(FAR)
        self.assertEqual((solved['status'], solved['scene_collisions'], solved['path_scene_collision']['first_at']), ('ok', [], None))
        self.assertTrue(solved['collision_free'])

    def test_target_inside_a_box_lists_the_pair_and_warns(self):
        solved = self.solve(self.target[:3])
        self.assertLess(solved['position_error_m'], 1e-3)
        self.assertTrue(solved['collision_free'])  # self-collision is unchanged and says nothing about the scene
        bodies = {(row['link'].split('/')[0], row['body']) for row in solved['scene_collisions']}
        self.assertIn(('arm', 'block'), bodies)
        self.assertTrue(all(row['depth_m'] > 0 for row in solved['scene_collisions']))
        self.assertEqual(solved['status'], 'warning')
        warning = next(w for w in solved['warnings'] if w['code'] == 'scene_collision')
        self.assertEqual(warning['pairs'], solved['scene_collisions'])
        self.assertIsNotNone(solved['path_scene_collision']['first_at'])

    def test_box_on_the_way_is_a_path_collision(self):
        clean = self.solve(FAR)
        kin = self.solver.local.backend.kin
        start = np.array([clean['diagnostics']['measured_q'][j] for j in self.d['joints']])
        end = np.array([clean['inputs'][a] for a in self.d['actuators']])
        middle, _ = kin.pose((start + end) / 2)
        solved = self.solve(middle)
        self.assertEqual(solved['scene_collisions'], [])
        path = solved['path_scene_collision']
        self.assertLess(path['first_at'], 1)
        self.assertIn('block', {row['body'] for row in path['pairs']})
        self.assertEqual(self.codes(solved) & {'scene_collision', 'path_scene_collision'}, {'path_scene_collision'})


if __name__ == '__main__':
    unittest.main()
