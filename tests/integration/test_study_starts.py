"""Study start states: the hand begins well clear of the object, and the object begins at rest on the desk."""
import json
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np

from ars.base.contracts.scene.start_state import draw, nominal, validate
from ars.world.scene.native_scene import native_scene

STUDY = Path(__file__).resolve().parents[2] / 'examples/benchmark/study'
CLEARANCE_M = .10   # nearest robot surface to the object; a thumb-index span away, plainly visible in the wide view
REST_GAP_M = .0005  # the drawn object touches its support to within this, and never overlaps it by more
SEEDS = range(64)
TASKS = {'coin': 'coin', 'card': 'card', 'lipstick': 'lipstick', 'laptop': 'laptop'}


class Start:
    """The compiled scene of one task with its declared start draws applied."""

    def __init__(self, name, instance):
        self.task = json.loads((STUDY / name / 'task.json').read_text(encoding='utf-8'))
        scene = native_scene(STUDY / name)
        self.model, self.data = scene.model, scene.data
        self.spec = validate(self.task['start_state'])
        self.home = self.data.qpos.copy()
        bodies = [self.model.body(g).name for g in self.model.geom_bodyid]
        solid = [g for g in range(self.model.ngeom) if self.model.geom_contype[g] or self.model.geom_conaffinity[g]]
        self.object = [g for g in solid if bodies[g].startswith(instance + '/')]
        robots = json.loads((STUDY / name / 'scene.json').read_text())['robots']
        arm_prefixes = tuple(robot['name'] + '/' for robot in robots)
        self.robot = [g for g in solid if bodies[g].startswith(arm_prefixes)]
        self.desk = [g for g in solid if self.model.geom(g).name.startswith('desk/')]
        self.free = [self.model.jnt_qposadr[j] for j in range(self.model.njnt)
                     if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and self.model.body(self.model.jnt_bodyid[j]).name.startswith(instance + '/')]
        assert self.object and self.robot and self.desk and self.free

    def place(self, values):
        (dx, dy, yaw), = values['objects']
        self.data.qpos[:] = self.home
        pivot = self.home[self.free[0]:self.free[0] + 2].copy()
        cos, sin = math.cos(yaw), math.sin(yaw)
        turn = np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
        for adr in self.free:
            rel = self.home[adr:adr + 2] - pivot
            self.data.qpos[adr:adr + 2] = pivot + [dx + cos * rel[0] - sin * rel[1], dy + sin * rel[0] + cos * rel[1]]
            turned = np.empty(4)
            mujoco.mju_mulQuat(turned, turn, self.home[adr + 3:adr + 7])
            self.data.qpos[adr + 3:adr + 7] = turned
        mujoco.mj_forward(self.model, self.data)

    def gap(self, others, limit):
        return min(mujoco.mj_geomDistance(self.model, self.data, a, b, limit, None)
                   for a in self.object for b in others)


class StudyStarts(unittest.TestCase):
    def test_bulb_has_one_arm_and_one_pedestal(self):
        bulb = STUDY / 'bulb'
        robots = json.loads((bulb / 'scene.json').read_text())['robots']
        self.assertEqual([robot['name'] for robot in robots], ['left_arm'])
        pedestal = bulb / 'room/study_room/meshes/robot_pedestals.obj'
        self.assertLess(max(float(line.split()[1]) for line in pedestal.read_text().splitlines()
                            if line.startswith('v ')), 0)

    def test_hand_is_clear_and_object_rests_on_the_desk(self):
        for name, instance in TASKS.items():
            start = Start(name, instance)
            draws = {'nominal': nominal(start.spec), 'reference': draw(start.spec, start.task['seed'], 0)}
            draws.update({seed: draw(start.spec, seed, 0) for seed in SEEDS})
            for label, values in draws.items():
                with self.subTest(task=name, start=label):
                    start.place(values)
                    self.assertGreaterEqual(start.gap(start.robot, .2), CLEARANCE_M)
                    self.assertLessEqual(abs(start.gap(start.desk, .05)), REST_GAP_M)


if __name__ == '__main__':
    unittest.main()
