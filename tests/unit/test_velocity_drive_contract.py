"""Velocity-drive schema and signed joint-speed Goal."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.base.contracts.scene.behavior import ObjectBehavior


class VelocityDriveContract(unittest.TestCase):
    def test_velocity_drive(self):
        drive = dict(joint='box/axis', mode='velocity', speed=-3, kv=2, force_limit=1,
                     when=dict(joint='box/switch', above=.3))
        raw = dict(drives=[drive])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'drive.json'
            path.write_text(json.dumps(ObjectBehavior.from_dict(raw).to_dict()), encoding='utf-8')
            self.assertEqual(ObjectBehavior.from_dict(json.loads(path.read_text(encoding='utf-8'))).to_dict(), raw)
        detent = dict(id='click', type='detent', joint=drive['joint'], pitch=.1, hold_force=1)
        for bad in (dict(drives=[{k: v for k, v in drive.items() if k != 'force_limit'}]),
                    dict(drives=[dict(drive, ke=1)]), dict(drives=[dict(joint='box/axis', ke=1, speed=2)]),
                    dict(raw, mechanisms=[detent])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ObjectBehavior.from_dict(bad)

    def test_joint_velocity_goal(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        raw = dict(kind='object_joint_velocity', subject='box/axis', lower=-3, upper=-2)
        goal = Goal.parse(raw)
        self.assertEqual(goal.to_dict(), raw)
        scene = SimpleNamespace(bodies=[], objects=[SimpleNamespace(name='box')], model_robots=[], robots=[])
        joint = dict(label='box/axis', type='REVOLUTE', q_start=1, qd_start=0)
        self.assertEqual(goal.check(scene, joints=[joint['label']], joint_types=['REVOLUTE']), [])
        self.assertIn('requires a hinge or slide', goal.check(scene, joints=[joint['label']], joint_types=['BALL'])[0])
        state = dict(joint_q=[0, 0], joint_qd=[-2.5, 0], articulations=dict(entities=[dict(joints=[joint])]))
        self.assertTrue(GoalEvaluator(goal)(state).success)
        state['joint_qd'][0] = 2.5
        self.assertFalse(GoalEvaluator(goal)(state).success)
