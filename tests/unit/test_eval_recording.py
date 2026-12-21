"""A multi-robot sample tick keeps the recorded commands and channel order."""
from unittest import TestCase
from unittest.mock import patch

from ars.front.cli.eval_recording import RecordingGap, control_ticks


class ControlRecordingTests(TestCase):
    def test_synchronized_targets_and_missing_tick(self):
        limits = dict(arm_actuators={"joint": None}, channels={"hand": {"fingers": {"actuators": ["b", "a"]}}})
        robots = [dict(instance=name, inputs=dict(joint=value, a=1, b=2))
                  for name, value in (("left", .1), ("right", .2))]
        samples = [dict(step=i, generation=3, model_robots=robots) for i in (0, 1)]
        spec = {name: limits for name in ("left", "right")}
        with patch("ars.front.cli.eval_recording.read_samples", return_value=samples):
            ticks, mode = control_ticks("recording.npz", spec, {})
            self.assertEqual(mode, "joint")
            self.assertEqual(ticks, [[dict(tool="ars_act", arguments=dict(robot=name,
                actuators=dict(joint=value), end_effector=dict(fingers=[2, 1])))
                for name, value in (("left", .1), ("right", .2))]])
            mounts = {robot: [1, 0, 0, 0, 0, 0, 1] for robot in spec}
            samples[1]["tcp_goals"] = {robot: dict(request_id=robot, generation=3, pose=[2, 0, 0, 0, 0, 0, 1])
                                      for robot in spec}
            ticks, mode = control_ticks("recording.npz", spec, mounts)
            self.assertEqual(mode, "eef")
            for call in ticks[0]:
                self.assertEqual(call["arguments"], dict(robot=call["arguments"]["robot"],
                                 position=(1, 0, 0), quaternion=(0, 0, 0, 1)))
            samples[-1]["step"] = 2
            with self.assertRaisesRegex(RecordingGap, "missing"):
                control_ticks("recording.npz", spec, {})
